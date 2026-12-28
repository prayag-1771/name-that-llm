"""Muse Glimmer in JAX and in 8 bits on GPUs: same numbers as the original? Runs on a free CPU that pretends to be two TPU chips."""
import os, subprocess, sys
if "INNER" not in os.environ:  # a process of its own: a crash inside JAX shows its message instead of silently ending the notebook
    if subprocess.run([sys.executable, "-c", "import transformers.models.muse_glimmer"]).returncode: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=True)
    p = subprocess.Popen([sys.executable, "-u", __file__], env=dict(os.environ, INNER="1", JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="", flush=True)
    assert p.wait() == 0, f"the check ended with exit code {p.returncode}"
    sys.exit()
import gc, json, time
import numpy as np
import torch
import jax, jax.numpy as jnp
import transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoTokenizer

import groups as G
import packed as K
import predict as P
import qwen3_jax as Q
import reader_jax as J
import resumable
import tpu
import validate as V

t0, N = time.time(), 8; say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); run, NAME = resumable.Run(), "meta-models/Muse-Glimmer-1.5-30B"; num = torch.from_numpy
say("transformers", transformers.__version__, "JAX", jax.__version__, "on", jax.device_count(), "chips")


def alike(label, a, b, mask, least):
    a, b = np.asarray(a, np.float64)[mask == 1], np.asarray(b, np.float64)[mask == 1]; cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    say(f"  {label}: lowest similarity {cos.min():.6f}, average {cos.mean():.6f}, largest difference {np.abs(a - b).max():.4f} (largest value {np.abs(b).max():.1f})"); assert cos.min() > least, "the versions differ"


# ---- 1. a small random model of the same build
folder = "/tmp/small-muse"; torch.manual_seed(0); real = J.fetch(NAME, N); say("downloaded", round(sum(os.path.getsize(os.path.join(real, x)) for x in os.listdir(real)) / 1e9, 1), "GB to", real); tok = G.tokenizer(real); say("tokenizer", type(tok).__name__, tok("[1] It's a well-known fact.", add_special_tokens=False)["input_ids"], "end", G.Layout(tok).end, [t.tolist() for t in G.Layout(tok).tags])
hf = AutoModel.from_config(AutoConfig.for_model("muse_glimmer_text", hidden_size=96, intermediate_size=160, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2, head_dim=16, vocab_size=202048, initializer_range=0.1)).float().eval()
with torch.no_grad():
    for p in hf.parameters():
        if p.ndim == 1: p.add_(torch.randn_like(p) * 0.3)
hf.save_pretrained(folder); tok.save_pretrained(folder); say("layers that do not know the positions", [i for i, t in enumerate(hf.config.layer_rope_theta) if t == 0])
rng = np.random.default_rng(0); mask = (np.arange(48) < np.array([48, 9, 30])[:, None]).astype(np.int64); ids = rng.integers(10, 200000, mask.shape)
see = torch.zeros(3, 1, 48, 48).masked_fill(num(mask)[:, None, None] == 0, torch.finfo(torch.float32).min)
with torch.no_grad():
    causal = hf(input_ids=num(ids), attention_mask=num(mask)).last_hidden_state.numpy(); both = hf(input_ids=num(ids), attention_mask={"full_attention": see, "sliding_attention": see}).last_hidden_state.numpy()
cfg, p = Q.load(folder, jnp.float32); f = lambda q, *a, **k: np.asarray(Q.hidden(cfg, q, jnp.asarray(ids), jnp.asarray(mask), *a, **k).astype(jnp.float32))
alike("every word sees the words before it", f(p, bidirectional=False), causal, mask, 0.9999); alike("every word sees every word", f(p), both, mask, 0.9999); say("  the two readings differ:", bool(np.abs(causal - both)[mask == 1].max() > 0.05))
lora = Q.init_lora(jax.random.key(0), p, 8); alike("LoRA at the start changes nothing", f(p, lora), both, mask, 0.9999)
g = jax.grad(lambda l: (Q.hidden(cfg, p, jnp.asarray(ids), jnp.asarray(mask), l) ** 2 * jnp.arange(96)).mean())(lora); say("  LoRA parts that get a gradient:", [k for k in g if float(jnp.abs(g[k]["b"]).max()) > 0]); assert set(g) == set(Q.LORA)

# ---- 2. the whole reader with random trained parts: TPU version against the version for GPUs, both in 8 bits
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X, lay = G.tokenise(tok, text), G.Layout(tok); say("word pieces per passage", round(float(np.mean([len(x) for x in X])), 1))
cfg, small = Q.load(folder, jnp.float32, 8, int8=True); net = J.init(jax.random.key(1), small, cfg["hidden_size"]); flat, tree = jax.tree.flatten(net)
net = jax.tree.unflatten(tree, [a + 0.01 * jax.random.normal(jax.random.key(i), a.shape) for i, a in enumerate(flat)]); tpu.keep("/tmp/tpu.npz", net); Q.pack(folder, "/tmp/packed", 8)
plan = G.split_all(np.flatnonzero(np.isin(prompts, sorted(set(prompts))[:3])), y, prompts, 3); batch = max((m[0] for m in G.steps([plan], lay.length(X), J.TOKENS, 1, rng)), key=lambda b: sum(map(len, b))); b, rows, at = J.arrays(lay, X, batch)
tpus = np.asarray(jax.jit(lambda p, w: jax.nn.log_softmax(J.scores(cfg, p, w, b)))(small, net))[at]; group = np.repeat(np.arange(len(batch)), [len(s) for s in batch])
gpus = P.read("/tmp/packed", "/tmp/tpu.npz", [text[i] for i in rows], group, devs=["cpu", "cpu"], split=2)["group"]; say("reader for GPUs against the reader for TPUs: largest difference", float(np.abs(gpus - tpus).max()), "typical size", float(np.abs(tpus).mean())); assert np.abs(gpus - tpus).max() < 0.02
*a, r = lay.arrays(X, batch); half = K.Packed("/tmp/packed", "/tmp/tpu.npz", ["cpu"], dtype=torch.float16)(*[num(z) for z in a]).float().log_softmax(-1).numpy(); say("the same with 16-bit numbers", float(np.abs(half - tpus).max()))
del hf, p, small, net, lora, g; gc.collect(); run.mark_done("small")

# ---- 3. the first eight layers of the real model on real passages
folder = real; c = AutoConfig.from_pretrained(folder); c = getattr(c, "text_config", c)
c.num_hidden_layers, c.layer_types, c.layer_rope_theta = N, c.layer_types[:N], c.layer_rope_theta[:N]; some = [X[i][:n] for i, n in ((0, 100), (900, 60), (2000, 100))]; T = max(map(len, some)); ids, mask = np.zeros((3, T), np.int64), np.zeros((3, T), np.int64)
for i, x in enumerate(some): ids[i, :len(x)], mask[i, :len(x)] = x, 1
with torch.device("meta"): hf = AutoModel.from_config(c)
parts, pre = {}, "model.language_model."
for file in sorted(x for x in os.listdir(folder) if x.endswith(".safetensors")):
    with safe_open(os.path.join(folder, file), "pt") as z:
        for k in z.keys():
            if k.startswith(pre) and (".layers." not in k or int(k.split("layers.")[1].split(".")[0]) < N): parts[k[len(pre):]] = z.get_tensor(k).to(torch.bfloat16)
hf.load_state_dict(parts, strict=True, assign=True); hf.rotary_emb = type(hf.rotary_emb)(c); hf.eval(); del parts; say("original loaded")
see = torch.zeros(3, 1, T, T, dtype=torch.bfloat16).masked_fill(num(mask)[:, None, None] == 0, torch.finfo(torch.bfloat16).min)
with torch.no_grad(): theirs = [h.float().numpy() for h in hf(input_ids=num(ids), attention_mask={"full_attention": see, "sliding_attention": see}, output_hidden_states=True).hidden_states]
theirs = theirs[len(theirs) - N:]; say("largest states of the original after each layer", [round(float(np.abs(h[mask == 1]).max()), 1) for h in theirs]); del hf; gc.collect()
cfg, p = Q.load(folder, jnp.bfloat16, N, int8=True); mine = np.asarray(Q.hidden(cfg, p, jnp.asarray(ids), jnp.asarray(mask), remat=False, tap=lambda x: x.astype(jnp.float32), taps=N)); del p; gc.collect()
for i in range(N - 1): alike(f"real model, layer {i + 1}, TPU version in 8 bits", mine[i], theirs[i], mask, 0.98)
Q.pack(folder, "/tmp/real", N); say("packed")
lm = K.Layers.__new__(K.Layers); lm.learned = lambda w: [q.update({k: (*q[k], torch.zeros(q[k][0].shape[0], 1), torch.zeros(1, q[k][0].shape[1])) for k in lm.big}) for _, q in lm.layers]; lm.__init__("/tmp/real", None, ["cpu"])  # 16-bit numbers take hours on a CPU; jobs/t09-muse-all-layers looks for overflows
with torch.no_grad():
    for i, x in lm.walk(num(ids), num(mask)):
        x = x.float().numpy(); assert np.isfinite(x[mask == 1]).all(), "overflow"; i < N and alike(f"real model, layer {i}, GPU version in 8 bits", x, theirs[i - 1], mask, 0.98)
del lm; gc.collect(); run.mark_done("real")
print("MATCH"); run.finish()

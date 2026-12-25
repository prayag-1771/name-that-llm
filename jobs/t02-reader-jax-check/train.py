"""Do the GPU reader and the TPU reader give the same scores and the same gradients? Runs on a free CPU that pretends to be two TPU chips."""
import os, subprocess, sys
if "INNER" not in os.environ:  # a process of its own: a crash inside JAX shows its message instead of silently ending the notebook
    p = subprocess.Popen([sys.executable, "-u", __file__], env=dict(os.environ, INNER="1", JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="", flush=True)
    assert p.wait() == 0, f"the check ended with exit code {p.returncode}"
    sys.exit()
import resource
import numpy as np
import psutil
import torch
import jax, jax.numpy as jnp
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import groups as G
import predict as P
import qwen3_jax as Q
import reader as T
import reader_jax as J
import resumable
import validate as V

memory = lambda at: print(f"  memory {at}: {psutil.Process().memory_info().rss / 1e9:.1f} GB now, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB at most, machine {psutil.virtual_memory().total / 1e9:.0f} GB", flush=True)
run = resumable.Run(); print("JAX", jax.__version__, "on", jax.device_count(), "chips"); folder = snapshot_download(T.MODEL); tok = AutoTokenizer.from_pretrained(folder); lay = G.Layout(tok)
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X = G.tokenise(tok, text)
torch.manual_seed(0); net = T.Reader(folder).float().eval()
with torch.no_grad():  # random weights everywhere, so that every part has an effect
    for k, p in net.named_parameters():
        if p.requires_grad and p.abs().max() == 0: p.normal_(0, 0.01)
cfg, params = Q.load(folder, jnp.float32, T.KEEP); num = lambda t: jnp.asarray(t.detach().numpy())
names = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
part = lambda k, w, grad=False: jnp.stack([num(getattr(l.get_submodule(names[k]), w).grad.T if grad else getattr(l.get_submodule(names[k]), w).T) for l in net.lm.layers])
mine = {"lora": {k: {"a": part(k, "a"), "b": part(k, "b")} for k in names}, "gain": jnp.stack([num(n.weight) for n in net.norms]), "bias": jnp.stack([num(n.bias) for n in net.norms]),
        "alone": num(net.alone.weight.T), "out": num(net.alone.bias), "versus": num(net.versus.weight.T)}
rng = np.random.default_rng(1); plan = G.split_all(np.flatnonzero(np.isin(prompts, sorted(set(prompts))[:2])), y, prompts, 3); batch = max((m[0] for m in G.steps([plan], lay.length(X), J.TOKENS, 1, rng)), key=lambda b: sum(map(len, b)))
*t, rows = lay.arrays(X, batch); a = net(*[torch.from_numpy(z) for z in t]).float().log_softmax(-1)
s = torch.randn(200, 18) * 3; share = (torch.randn(200, 18) * 4).log_softmax(-1); u = torch.randint(0, 18, (200,)); one, two = T.losses(s, u, share).numpy(), np.asarray(J.losses(num(s), num(u), num(share)))
print("loss with source shares: largest difference", float(np.abs(one - two).max()), "typical size", float(np.abs(one).mean())); assert np.abs(one - two).max() < 1e-3
b, rows2, at = J.arrays(lay, X, batch); assert (rows == rows2).all(); n = len(rows); print("group sizes", [len(s) for s in batch], "padded to", b["ids"].shape, "on", J.COPIES, "chips", flush=True)
target = np.zeros(b["real"].shape, np.int32); target[at] = y[rows]; params, mine, b = jax.tree.map(lambda a: jax.device_put(a, J.SAME), params), jax.device_put(mine, J.SAME), jax.device_put(b, J.PARTS)
score = jax.jit(lambda p, w: jax.nn.log_softmax(J.scores(cfg, p, w, b)))
slope = jax.jit(jax.grad(lambda w, p: (jnp.take_along_axis(jax.nn.log_softmax(J.scores(cfg, p, w, b)), target[..., None], -1)[..., 0] * b["real"]).sum() / n))
other = np.asarray(score(params, mine))[at]; gap = float(np.abs(other - a.detach().numpy()).max())
print("scores: largest difference", gap, "typical size", float(np.abs(other).mean()), flush=True); memory("after the scores")
a[torch.arange(n), torch.as_tensor(y[rows])].mean().backward(); memory("after the GPU reader's gradient"); g = jax.block_until_ready(slope(mine, params)); memory("after the TPU reader's gradient")
cos = lambda p, q: float((p * q).sum() / jnp.linalg.norm(p.ravel()) / jnp.linalg.norm(q.ravel()))
same = {**{f"{k}.{w}": cos(g["lora"][k][w], part(k, w, True)) for k in names for w in "ab"}, "alone": cos(g["alone"], num(net.alone.weight.grad.T)), "versus": cos(g["versus"], num(net.versus.weight.grad.T))}
print("gradient similarity", {k: round(v, 6) for k, v in same.items()}); assert gap < 0.01 and min(same.values()) > 0.999, "the two versions differ"; del params
_, small = Q.load(folder, jnp.float32, T.KEEP, int8=True); small = jax.tree.map(lambda a: jax.device_put(a, J.SAME), small); low, gi = np.asarray(score(small, mine))[at], slope(mine, small)
print("8-bit weights: largest score difference", float(np.abs(low - other).max()), "lowest gradient similarity", round(min(cos(g["lora"][k][w], gi["lora"][k][w]) for k in names for w in "ab"), 4), flush=True)
flat, _ = jax.tree_util.tree_flatten_with_path(jax.device_get(mine)); np.savez("/tmp/tpu.npz", **{jax.tree_util.keystr(k): v for k, v in flat})
back = P.load_weights("/tmp/tpu.npz"); own = {k: p for k, p in net.named_parameters() if p.requires_grad}
assert set(back) == set(own), sorted(set(back) ^ set(own))[:5]
print("TPU weights converted for the GPU: largest difference", max(float((back[k] - own[k].detach()).abs().max()) for k in own), "over", len(own), "parts")
Q.pack(folder, "/tmp/packed", T.KEEP); print("packed for the GPU: GB", round(sum(os.path.getsize(f"/tmp/packed/{f}") for f in os.listdir("/tmp/packed")) / 1e9, 2), flush=True)
r = P.read("/tmp/packed", "/tmp/tpu.npz", [text[i] for i in rows], t[-1], devs=["cpu", "cpu"], split=2)["group"]
print("8-bit reader for GPUs against the 8-bit TPU reader: largest difference", float(np.abs(r - low).max())); assert np.abs(r - low).max() < 0.02
print("MATCH"); run.finish()

"""Does the JAX version give the same numbers as the original models? Runs on a free CPU.

Qwen3 is checked with real weights, its relatives with small random models of the same build.
"""
import numpy as np
import torch
import jax, jax.numpy as jnp
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel

import qwen3_jax as Q
import resumable

run = resumable.Run(); rng = np.random.default_rng(0); folders = {"Qwen3-0.6B-Base": snapshot_download("Qwen/Qwen3-0.6B-Base")}
for kind in ("qwen2", "mistral", "llama", "phi3", "seed_oss"):
    torch.manual_seed(0); folders[f"small {kind}"] = f"/tmp/{kind}"
    AutoModel.from_config(AutoConfig.for_model(kind, hidden_size=96, intermediate_size=160, num_hidden_layers=6, num_attention_heads=8, num_key_value_heads=4, vocab_size=600, max_position_embeddings=2048,
                                               pad_token_id=0, bos_token_id=1, eos_token_id=2, initializer_range=0.1)).save_pretrained(f"/tmp/{kind}")
ok = []


def check(label, a, b, mask):
    a, b = a[mask == 1], b[mask == 1]
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    print(f"  {label}: largest difference {np.abs(a - b).max():.5f} (typical size {np.abs(b).mean():.3f}), lowest similarity {cos.min():.6f}, average {cos.mean():.6f}", flush=True); ok.append(float(cos.min())); return cos


for name, folder in folders.items():
    cfg, p = Q.load(folder, jnp.float32); print(name, {k: cfg.get(k) for k in ("model_type", "num_hidden_layers", "hidden_size", "num_key_value_heads")}, sorted(p["layers"]), flush=True)
    mask = (np.arange(48) < np.array([48, 9, 30])[:, None]).astype(np.int64); ids = rng.integers(10, 600, mask.shape)
    hf = AutoModel.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval(); t = torch.from_numpy
    see = torch.zeros(3, 1, 48, 48).masked_fill(t(mask)[:, None, None] == 0, torch.finfo(torch.float32).min)
    with torch.no_grad():
        causal = hf(input_ids=t(ids), attention_mask=t(mask)).last_hidden_state.numpy()
        both = hf(input_ids=t(ids), attention_mask={"full_attention": see} if name.startswith("Qwen3") or "qwen2" in name else see).last_hidden_state.numpy()
    ids, m = jnp.asarray(ids), jnp.asarray(mask); f = lambda q, *a, **k: np.asarray(Q.hidden(cfg, q, ids, m, *a, **k).astype(jnp.float32))
    check("causal", f(p, bidirectional=False), causal, mask); check("every word sees every word", f(p), both, mask)
    print("  the two readings differ:", bool(np.abs(causal - both)[mask == 1].max() > 0.05))
    lora = Q.init_lora(jax.random.key(0), p, 8); check("LoRA at the start changes nothing", f(p, lora), both, mask)
    if name.startswith("Qwen3"):
        low = AutoModel.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="eager").eval()  # rounding costs the original something too
        with torch.no_grad(): theirs = check("the original in bfloat16", low(input_ids=t(np.asarray(ids)), attention_mask={"full_attention": see.to(torch.bfloat16)}).last_hidden_state.float().numpy(), both, mask)
        ours = check("bfloat16, as on the TPU", f(jax.tree.map(lambda a: a.astype(jnp.bfloat16), p)), both, mask); del ok[-2:]
        assert 1 - ours.mean() < 2 * (1 - theirs.mean()) and 1 - ours.min() < 3 * (1 - theirs.min()), "bfloat16 loses more than in the original"
        g = jax.grad(lambda l: (Q.hidden(cfg, p, ids, m, l) ** 2).mean())(lora)
        print("  every LoRA part gets a gradient:", all(bool(jnp.abs(g[k]["b"]).max() > 0) for k in Q.LORA))
assert min(ok) > 0.9999, "the JAX version does not match"
print("MATCH"); run.finish()

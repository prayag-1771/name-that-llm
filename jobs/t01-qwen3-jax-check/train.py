"""Does the JAX version of Qwen3 give the same numbers as the original? Runs on a free CPU."""
import os
import numpy as np
import torch
import jax, jax.numpy as jnp
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

import qwen3_jax as Q
import resumable

run = resumable.Run()
name = os.environ.get("NTL_MODEL", "Qwen/Qwen3-0.6B-Base"); folder = snapshot_download(name)
tok = AutoTokenizer.from_pretrained(folder)
texts = ["When gray wolves returned to Yellowstone in 1995, they altered more than the park's food web.",
         "Short one.", "Punctuation — dashes; colons: and \u201cquotes\u201d — is where writers differ, not in what they say but in how they pause."]
e = tok(texts, return_tensors="pt", padding=True, padding_side="right"); mask = e["attention_mask"].numpy(); print("shape", mask.shape)
hf = AutoModel.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
cfg, p = Q.load(folder, jnp.float32); print({k: cfg.get(k) for k in ("num_hidden_layers", "hidden_size", "head_dim", "num_key_value_heads")}, flush=True)
ids = jnp.asarray(e["input_ids"].numpy())


def check(label, a, b):
    a, b = a[mask == 1], b[mask == 1]
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    print(f"{label}: largest difference {np.abs(a - b).max():.5f} (typical size {np.abs(b).mean():.3f}), lowest similarity {cos.min():.6f}", flush=True); return float(cos.min())


with torch.no_grad():
    causal = hf(**e).last_hidden_state.numpy()
    see = torch.zeros(len(texts), 1, mask.shape[1], mask.shape[1]).masked_fill(e["attention_mask"][:, None, None] == 0, torch.finfo(torch.float32).min)
    both = hf(input_ids=e["input_ids"], attention_mask={"full_attention": see}).last_hidden_state.numpy()
ok = [check("causal", np.asarray(Q.hidden(cfg, p, ids, jnp.asarray(mask), bidirectional=False)), causal),
      check("bidirectional", np.asarray(Q.hidden(cfg, p, ids, jnp.asarray(mask))), both)]
print("causal and bidirectional really differ:", bool(np.abs(causal - both)[mask == 1].max() > 0.1))
lora = Q.init_lora(jax.random.key(0), p, 8)
ok.append(check("LoRA at start changes nothing", np.asarray(Q.hidden(cfg, p, ids, jnp.asarray(mask), lora)), both))
low = jax.tree.map(lambda a: a.astype(jnp.bfloat16), p)
check("bfloat16 (as on the TPU)", np.asarray(Q.hidden(cfg, low, ids, jnp.asarray(mask)).astype(jnp.float32)), both)
g = jax.grad(lambda l: (Q.hidden(cfg, p, ids, jnp.asarray(mask), l) ** 2).mean())(lora)
print("every LoRA part gets a gradient:", all(bool(jnp.abs(g[k]["b"]).max() > 0) for k in Q.LORA))
assert min(ok) > 0.9999, "the JAX version does not match"
print("MATCH"); run.finish()

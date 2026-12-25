"""Qwen3 in plain JAX, for training LoRA text classifiers on a TPU.

Layers are stacked and scanned, so compiling is quick and memory stays low. `bidirectional` drops the
causal mask: a reader that classifies a finished passage may look at all of it.
"""
import glob, json, os

import jax
import jax.numpy as jnp
import numpy as np

LORA = ("q", "k", "v", "o", "gate", "up", "down")
NAMES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
         "qn": "self_attn.q_norm", "kn": "self_attn.k_norm", "n1": "input_layernorm", "n2": "post_attention_layernorm"}


def load(folder, dtype=jnp.bfloat16, keep=None, int8=False):
    """Read a Hugging Face Qwen3 folder. Returns the settings and the weights, layers stacked on the first axis.
    keep: use only this many layers from the bottom.
    int8: store the big matrices in 8 bits, one scale per output column. They are never trained, only LoRA is."""
    import torch
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(folder, "config.json"))); cfg["num_hidden_layers"] = keep or cfg["num_hidden_layers"]
    where = {k: f for f in glob.glob(os.path.join(folder, "*.safetensors")) for k in safe_open(f, "pt").keys()}
    files = {f: safe_open(f, "pt") for f in set(where.values())}
    pre = "model." if any(k.startswith("model.") for k in where) else ""

    def get(name, flip=False):
        t = files[where[pre + name]].get_tensor(pre + name).to(torch.float32).numpy()
        return (t.T if flip else t).astype(np.float16 if dtype == jnp.float16 else np.float32)

    def stack(key, name):
        first = get(f"layers.0.{name}.weight", key in LORA)
        out = np.empty((cfg["num_hidden_layers"], *first.shape), np.float32)
        for i in range(len(out)):
            out[i] = get(f"layers.{i}.{name}.weight", key in LORA)
        if int8 and key in LORA:
            size = np.maximum(np.abs(out).max(1, keepdims=True), 1e-12) / 127
            for i in range(len(out)):
                out[i] = np.rint(out[i] / size[i])
            return {"int8": jnp.asarray(out.astype(np.int8)), "size": jnp.asarray(size.astype(dtype))}
        return jnp.asarray(out.astype(dtype))

    return cfg, {"emb": jnp.asarray(get("embed_tokens.weight"), dtype), "norm": jnp.asarray(get("norm.weight"), dtype),
                 "layers": {k: stack(k, n) for k, n in NAMES.items()}}


def init_lora(key, params, rank):
    out = {}
    for k, r in zip(LORA, jax.random.split(key, len(LORA))):
        w = params["layers"][k]; n, a, b = (w["int8"] if isinstance(w, dict) else w).shape
        out[k] = {"a": jax.random.uniform(r, (n, a, rank), jnp.float32, -1, 1) / np.sqrt(a), "b": jnp.zeros((n, rank, b), jnp.float32)}
    return out


def rms(x, w, eps):
    y = x.astype(jnp.float32)
    return (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps)).astype(x.dtype) * w


def rope(x, cos, sin):
    a, b = jnp.split(x, 2, -1)
    return x * cos + jnp.concatenate([-b, a], -1) * sin


def hidden(cfg, params, ids, mask, lora=None, scale=1.0, bidirectional=True, remat=True, tap=None, taps=8):
    """Last hidden states, batch x length x width. mask: 1 for real tokens; padding goes on the right.
    With tap, returns tap(states) at `taps` evenly spaced depths instead, stacked on the first axis."""
    H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    D, eps = cfg.get("head_dim") or cfg["hidden_size"] // H, cfg["rms_norm_eps"]
    theta = cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"]
    B, T = ids.shape
    x = params["emb"][ids]; dt = x.dtype
    ang = jnp.arange(T)[:, None] / theta ** (jnp.arange(0, D, 2) / D); ang = jnp.concatenate([ang, ang], -1)
    cos, sin = jnp.cos(ang).astype(dt)[None, :, None], jnp.sin(ang).astype(dt)[None, :, None]
    see = mask[:, None, None, :].astype(bool)
    if not bidirectional:
        see = see & jnp.tril(jnp.ones((T, T), bool))[None, None]

    def block(x, pl):
        p, l = pl

        def lin(k, v):
            w = p[k]; y = (v @ w["int8"].astype(dt)) * w["size"][0] if isinstance(w, dict) else v @ w
            return y if l is None else y + ((v @ l[k]["a"].astype(dt)) @ l[k]["b"].astype(dt)) * jnp.asarray(scale, dt)
        h = rms(x, p["n1"], eps)
        q = rope(rms(lin("q", h).reshape(B, T, H, D), p["qn"], eps), cos, sin)
        k = rope(rms(lin("k", h).reshape(B, T, KV, D), p["kn"], eps), cos, sin)
        v = lin("v", h).reshape(B, T, KV, D)
        k, v = jnp.repeat(k, H // KV, 2), jnp.repeat(v, H // KV, 2)
        s = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) / np.sqrt(D)
        w = jax.nn.softmax(jnp.where(see, s, -1e30), -1).astype(dt)
        x = x + lin("o", jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(B, T, H * D))
        h = rms(x, p["n2"], eps)
        return x + lin("down", jax.nn.silu(lin("gate", h)) * lin("up", h)), None

    step, stack = jax.checkpoint(block) if remat else block, (params["layers"], lora)
    if tap:
        def part(x, pl):
            x, _ = jax.lax.scan(step, x, pl)
            return x, tap(x)
        return jax.lax.scan(part, x, jax.tree.map(lambda a: a.reshape(taps, -1, *a.shape[1:]), stack))[1]
    x, _ = jax.lax.scan(step, x, stack)
    return rms(x, params["norm"], eps)

"""Qwen3 and its relatives (Qwen2.5, Mistral, Llama 2, Phi-4, Seed-OSS, Muse Glimmer) in plain JAX, for training LoRA text classifiers on TPUs.

Layers are stacked and scanned, so compiling is quick and memory stays low. `bidirectional` drops the
causal mask: a reader that classifies a finished passage may look at all of it.
"""
import glob, json, os, shutil
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as S

LORA = ("q", "k", "v", "o", "gate", "up", "down", "ag")
NAMES = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
         "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight", "down": "mlp.down_proj.weight",
         "n1": "input_layernorm.weight", "n2": "post_attention_layernorm.weight"}
SOME = {"qn": "self_attn.q_norm.weight", "kn": "self_attn.k_norm.weight",  # only Qwen3 has these
        "qb": "self_attn.q_proj.bias", "kb": "self_attn.k_proj.bias", "vb": "self_attn.v_proj.bias"}  # and only Qwen2.5 these
# Muse Glimmer: a gate on what the attention found, a second norm after each half of a layer, and every fourth layer does not know the positions
MUSE = {**NAMES, "n2": "pre_feedforward_layernorm.weight", "p1": "post_attention_layernorm.weight", "p2": "post_feedforward_layernorm.weight", "ag": "self_attn.gate_proj.weight"}


def placement(mesh):
    """Puts the parts of a model on a mesh with the axes data and model: a copy for every row of chips, big matrices cut over its columns."""
    wide, tall = S(None, None, "model"), S(None, "model")
    rule = {**{k + s: wide for k in ("q", "k", "v", "gate", "up", "ag") for s in ("", "_size")}, "o": tall, "down": tall, "qb": tall, "kb": tall, "vb": tall, "emb": tall, "head": S("model", None)}
    return lambda key, a: jax.device_put(a, NamedSharding(mesh, rule.get(key, S())))


def load(folder, dtype=jnp.bfloat16, keep=None, int8=False, put=lambda key, a: jnp.asarray(a), head=False, only=None):
    """Read a Hugging Face folder. Returns the settings and the weights, layers stacked on the first axis.
    keep: use only this many layers from the bottom.
    int8: store the big matrices in 8 bits, one scale per output column. They are never trained, only LoRA is.
    put: moves a finished part to its chips, see placement().
    head: also read the matrix that turns the last states into scores for the next word.
    only: read just these kinds of weights of the layers."""
    import torch
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(folder, "config.json"))); cfg = cfg.get("text_config", cfg); n = cfg["num_hidden_layers"] = keep or cfg["num_hidden_layers"]
    turn = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    assert turn.get("rope_type", turn.get("type", "default")) == "default" and cfg.get("hidden_act", cfg.get("hidden_activation", "silu")) == "silu", "this kind of model is not supported"
    muse = cfg.get("model_type", "").startswith("muse_glimmer"); names = MUSE if muse else NAMES
    where = {k: f for f in glob.glob(os.path.join(folder, "*.safetensors")) for k in safe_open(f, "pt").keys()}
    files = {f: safe_open(f, "pt") for f in set(where.values())}; pre = next(k for k in where if k.endswith("embed_tokens.weight"))[:-len("embed_tokens.weight")]
    H, KV, F = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"]; D = cfg.get("head_dim") or cfg["hidden_size"] // H
    glued = {"q": ("self_attn.qkv_proj.weight", 0, H * D), "k": ("self_attn.qkv_proj.weight", H * D, (H + KV) * D), "v": ("self_attn.qkv_proj.weight", (H + KV) * D, (H + 2 * KV) * D),
             "gate": ("mlp.gate_up_proj.weight", 0, F), "up": ("mlp.gate_up_proj.weight", F, 2 * F)} if f"{pre}layers.0.self_attn.qkv_proj.weight" in where else {}  # Phi stores these as one matrix
    read = lambda name: files[where[name]].get_tensor(name).to(torch.float32).numpy(); get = lambda name: read(pre + name)

    def part(i, key):
        if key in glued:
            name, a, b = glued[key]; w = get(f"layers.{i}.{name}")[a:b]
        else:
            w = get(f"layers.{i}.{ {**names, **SOME}[key]}")
        return w.T if key in LORA else 1 + w if muse else w  # Muse stores its norms as differences from 1

    def stack(key):
        first, small = part(0, key), int8 and key in LORA
        out, size = np.empty((n, *first.shape), np.int8 if small else np.float32), np.empty((n, 1, first.shape[-1]), np.float32)

        def fill(i):
            w = part(i, key)
            if small:
                size[i] = np.maximum(np.abs(w).max(0, keepdims=True), 1e-12) / 127; w = np.rint(w / size[i])
            out[i] = w
        list(threads.map(fill, range(n)))
        return {"int8": put(key, out), "size": put(key + "_size", size.astype(dtype))} if small else put(key, out.astype(dtype))

    with ThreadPoolExecutor(min(8, os.cpu_count())) as threads:  # every thread needs a few GB of memory
        emb = get("embed_tokens.weight")
        if muse: emb = emb / np.sqrt(np.square(emb).mean(1, keepdims=True) + cfg["rms_norm_eps"])  # this model normalises every word vector first
        out = {"emb": put("emb", emb.astype(dtype)), "norm": put("norm", get("norm.weight").astype(dtype)),
               "layers": {k: stack(k) for k in [*names, *(k for k, name in SOME.items() if f"{pre}layers.0.{name}" in where)] if not only or k in only}}
    if muse: out["layers"]["turn"] = put("turn", np.array([t != 0 for t in cfg["layer_rope_theta"][:n]], np.float32))
    if head: out["head"] = put("head", read(next((k for k in where if k.endswith("lm_head.weight")), pre + "embed_tokens.weight")).astype(dtype))  # small models use the embeddings twice
    return cfg, out


def pack(folder, out, keep=None, head=False, only=None):
    """Write the 8-bit form of a model to a folder, one file per kind of weight. packed.py reads it on GPUs without the original model.
    head: an imitator also needs the matrix that gives scores for the next word. Small models use the embeddings for that, then nothing is added.
    only: write just these kinds of weights, for a model too big for the output of one notebook. The parts belong into one folder later."""
    os.makedirs(out, exist_ok=True); head = head and not json.load(open(os.path.join(folder, "config.json"))).get("tie_word_embeddings", False)
    cfg, _ = load(folder, np.float32, keep, True, lambda key, a: np.save(os.path.join(out, key + ".npy"), a.astype(np.float16) if key in ("emb", "head") else a), head, only)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    for f in os.listdir(folder):
        if "token" in f or f in ("vocab.json", "merges.txt"):
            shutil.copy(os.path.join(folder, f), out)


def init_lora(key, params, rank):
    out = {}; big = [k for k in LORA if k in params["layers"]]
    for k, r in zip(big, jax.random.split(key, len(big))):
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
    D, eps = cfg.get("head_dim") or cfg["hidden_size"] // H, cfg["rms_norm_eps"]; sharp, after = cfg.get("qk_scale_factor"), cfg.get("post_norm_eps")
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
            if k + "b" in p:
                y = y + p[k + "b"]
            return y if l is None else y + ((v @ l[k]["a"].astype(dt)) @ l[k]["b"].astype(dt)) * jnp.asarray(scale, dt)
        h = rms(x, p["n1"], eps)
        q, k, v = lin("q", h).reshape(B, T, H, D), lin("k", h).reshape(B, T, KV, D), lin("v", h).reshape(B, T, KV, D)
        if "qn" in p:
            q, k = rms(q, p["qn"], eps), rms(k, p["kn"], eps)
        if sharp:
            q, k = rms(q, 1, eps), rms(k, 1, eps)
        t = p["turn"].astype(dt) if "turn" in p else None; c, s = (cos, sin) if t is None else (cos * t + (1 - t), sin * t)
        q, k = rope(q, c, s), rope(k, c, s)
        k, v = jnp.repeat(k, H // KV, 2), jnp.repeat(v, H // KV, 2)
        s = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) * (sharp or 1) / np.sqrt(D)
        w = jax.nn.softmax(jnp.where(see, s, -1e30), -1).astype(dt); y = jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(B, T, H * D)
        y = lin("o", y * jax.nn.sigmoid(lin("ag", h)) if "ag" in p else y); x = x + (rms(y, p["p1"], after) if "p1" in p else y)
        h = rms(x, p["n2"], eps); y = lin("down", jax.nn.silu(lin("gate", h)) * lin("up", h))
        return x + (rms(y, p["p2"], after) if "p2" in p else y), None

    step, stack = jax.checkpoint(block) if remat else block, (params["layers"], lora)
    if tap:
        def part(x, pl):
            x, _ = jax.lax.scan(step, x, pl)
            return x, tap(x)
        return jax.lax.scan(part, x, jax.tree.map(lambda a: a.reshape(taps, -1, *a.shape[1:]), stack))[1]
    x, _ = jax.lax.scan(step, x, stack)
    return rms(x, params["norm"], eps)

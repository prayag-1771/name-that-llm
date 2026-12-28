"""Would a reader or an imitator fit on a Kaggle TPU (8 chips, 16 GB each)? Compiles one real training step for shapes only; no weights are loaded.

    PYTHONPATH=.:../pipeline python jobs/t03-tpu-rehearsal/fit.py phi-4 2 40 4096 512

The arguments are the model, the chips that share one copy of it, the number of layers (a multiple of 8), the tokens per pack and the length of a row.
A sixth argument, for example 8, means an imitator that looks at this many depths; it needs all layers.
The estimate comes from the CPU compiler, so leave some room.
"""
import os, sys, time, types
name, split, keep, tokens = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; depths = sys.argv[6] if len(sys.argv) > 6 else ""
os.environ.update(XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu", NTL_TOKENS=tokens, NTL_KEEP=keep, NTL_SPLIT=split, NTL_DEPTHS=depths or "8")
for m, a in (("huggingface_hub", "snapshot_download"), ("transformers", "AutoTokenizer")):
    s = types.ModuleType(m); setattr(s, a, None); sys.modules[m] = s
import jax, jax.numpy as jnp, numpy as np
import imitator_jax as I, qwen3_jax as Q, reader_jax as J, tpu
M = {"muse-30b": (6656, 32, 2, 128, 19968, 202048, "muse"), "qwen3-4b": (2560, 32, 8, 128, 9728, 151936, "qwen3"), "qwen3-8b": (4096, 32, 8, 128, 12288, 151936, "qwen3"), "qwen3-14b": (5120, 40, 8, 128, 17408, 151936, "qwen3"), "phi-4": (5120, 40, 10, 128, 17920, 100352, "phi3"), "mistral-24b": (5120, 32, 8, 128, 32768, 131072, "mistral"), "qwen2.5-32b": (5120, 40, 8, 128, 27648, 152064, "qwen2"), "seed-oss-36b": (5120, 80, 8, 128, 27648, 155136, "qwen2")}
W, H, KV, D, F, VOC, kind = M[name]; L = int(keep); cfg = dict(num_hidden_layers=L, hidden_size=W, num_attention_heads=H, num_key_value_heads=KV, head_dim=D, intermediate_size=F, rms_norm_eps=1e-6, rope_theta=1e6)
put, bf = Q.placement(J.MESH), jnp.bfloat16
where = {}; real = jax.device_put; jax.device_put = lambda a, s: s  # placement() moves arrays; here only the place it would choose is wanted
for k in ("q","k","v","o","gate","up","down","q_size","k_size","v_size","o_size","gate_size","up_size","down_size","ag","ag_size","qb","kb","vb","emb","head","norm","n1","n2","qn","kn","p1","p2","turn"): where[k] = put(k, None)
jax.device_put = real
spec = lambda k, *s, t=bf: jax.ShapeDtypeStruct(s, t, sharding=where[k])
big = {"q": (W, H * D), "k": (W, KV * D), "v": (W, KV * D), "o": (H * D, W), "gate": (W, F), "up": (W, F), "down": (F, W)}
lay = {k: {"int8": spec(k, L, *s, t=jnp.int8), "size": spec(k + "_size", L, 1, s[1])} for k, s in big.items()} | {"n1": spec("n1", L, W), "n2": spec("n2", L, W)}
if kind == "muse":
    lay |= {"ag": {"int8": spec("ag", L, W, H * D, t=jnp.int8), "size": spec("ag_size", L, 1, H * D)}, "p1": spec("p1", L, W), "p2": spec("p2", L, W), "turn": spec("turn", L, t=jnp.float32)}
    cfg |= dict(qk_scale_factor=3.87, post_norm_eps=1e-8)
if kind == "qwen3": lay |= {"qn": spec("qn", L, D), "kn": spec("kn", L, D)}
if kind == "qwen2": lay |= {"qb": spec("qb", L, H * D), "kb": spec("kb", L, KV * D), "vb": spec("vb", L, KV * D)}
p = {"emb": spec("emb", VOC, W), "norm": spec("norm", W), "layers": lay}
same = lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=J.SAME)
part = lambda *s, t=jnp.int32: jax.ShapeDtypeStruct(s, t, sharding=J.PARTS); T, key = int(sys.argv[5]), jax.random.key(0); N = J.room(int(tokens))(T)
if depths:
    net = jax.eval_shape(lambda: I.init(key, cfg, p, np.zeros((I.C, I.G.WORDS)))); loss = lambda params, net, b, key: I.loss(cfg, params, net, b)
    p |= {"head": spec("head", VOC, W), "some": spec("norm", I.G.WORDS, W), "size": spec("norm", I.G.WORDS, t=jnp.float32)}
    b = {k: part(N, T) for k in ("ids", "word", "mask", "slot")} | {"real": part(N, T, t=jnp.float32), "author": part(N), "weight": part(N, t=jnp.float32)}
else:
    net = jax.eval_shape(lambda: J.init(key, p, W)); loss = lambda params, net, b, key: (J.losses(J.scores(cfg, params, net, b[0], key), b[1], b[3]) * b[2]).sum() / b[2].sum()
    b = {"ids": part(N, T), "mask": part(N, T), "seg": part(N, T), "last": part(N, 4), "real": part(N, 4, t=jnp.float32)}, part(N, 4), part(N, 4, t=jnp.float32), part(N, 4, J.C, t=jnp.float32)
trainer = tpu.Trainer(None, print, None, loss); net = jax.tree.map(same, net); opt = jax.tree.map(same, jax.eval_shape(trainer.tx.init, net)); t = time.time()
m = trainer.train.lower(p, net, opt, b, jnp.float32(1e-4), jax.eval_shape(lambda: key)).compile().memory_analysis()
print(f"{'imitator' if depths else 'reader'} {name:12s} {keep:>2s} layers, {split} chip(s) per copy, {N:3d} rows x {T}: weights {m.argument_size_in_bytes / 1e9:5.1f} GB + work {m.temp_size_in_bytes / 1e9:5.1f} GB = {(m.argument_size_in_bytes + m.temp_size_in_bytes) / 1e9:5.1f} GB per chip (compiled in {time.time() - t:.0f} s)", flush=True)

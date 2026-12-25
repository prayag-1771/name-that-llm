"""Would a reader fit on a Kaggle TPU (8 chips, 16 GB each)? Compiles one real training step for shapes only; no weights are loaded.

    PYTHONPATH=.:../pipeline python jobs/t03-tpu-rehearsal/fit.py phi-4 2 40 4096 512

The arguments are the model, the chips that share one copy of it, the number of layers (a multiple of 8), the tokens per pack and the length of a row.
The estimate comes from the CPU compiler, so leave some room.
"""
import os, sys, time, types
name, split, keep, tokens = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ.update(XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu", NTL_TOKENS=tokens, NTL_KEEP=keep, NTL_SPLIT=split)
for m, a in (("huggingface_hub", "snapshot_download"), ("transformers", "AutoTokenizer")):
    s = types.ModuleType(m); setattr(s, a, None); sys.modules[m] = s
import jax, jax.numpy as jnp, optax
import qwen3_jax as Q, reader_jax as J
M = {"qwen3-14b": (5120, 40, 8, 128, 17408, 151936, "qwen3"), "phi-4": (5120, 40, 10, 128, 17920, 100352, "phi3"), "mistral-24b": (5120, 32, 8, 128, 32768, 131072, "mistral"), "qwen2.5-32b": (5120, 40, 8, 128, 27648, 152064, "qwen2"), "seed-oss-36b": (5120, 80, 8, 128, 27648, 155136, "qwen2")}
W, H, KV, D, F, VOC, kind = M[name]; L = int(keep); cfg = dict(num_hidden_layers=L, hidden_size=W, num_attention_heads=H, num_key_value_heads=KV, head_dim=D, intermediate_size=F, rms_norm_eps=1e-6, rope_theta=1e6)
put, bf = Q.placement(J.MESH), jnp.bfloat16
where = {}; real = jax.device_put; jax.device_put = lambda a, s: s  # placement() moves arrays; here only the place it would choose is wanted
for k in ("q","k","v","o","gate","up","down","q_size","k_size","v_size","o_size","gate_size","up_size","down_size","qb","kb","vb","emb","norm","n1","n2","qn","kn"): where[k] = put(k, None)
jax.device_put = real
spec = lambda k, *s, t=bf: jax.ShapeDtypeStruct(s, t, sharding=where[k])
big = {"q": (W, H * D), "k": (W, KV * D), "v": (W, KV * D), "o": (H * D, W), "gate": (W, F), "up": (W, F), "down": (F, W)}
lay = {k: {"int8": spec(k, L, *s, t=jnp.int8), "size": spec(k + "_size", L, 1, s[1])} for k, s in big.items()} | {"n1": spec("n1", L, W), "n2": spec("n2", L, W)}
if kind == "qwen3": lay |= {"qn": spec("qn", L, D), "kn": spec("kn", L, D)}
if kind == "qwen2": lay |= {"qb": spec("qb", L, H * D), "kb": spec("kb", L, KV * D), "vb": spec("vb", L, KV * D)}
p = {"emb": spec("emb", VOC, W), "norm": spec("norm", W), "layers": lay}
same = lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=J.SAME)
n, r = 2 * J.TAPS, J.RANK
net = {"lora": {k: {"a": jax.ShapeDtypeStruct((L, s[0], r), jnp.float32), "b": jax.ShapeDtypeStruct((L, r, s[1]), jnp.float32)} for k, s in big.items()}, "gain": jax.ShapeDtypeStruct((n, W), jnp.float32), "bias": jax.ShapeDtypeStruct((n, W), jnp.float32),
       "alone": jax.ShapeDtypeStruct((n * W, J.C), jnp.float32), "out": jax.ShapeDtypeStruct((J.C,), jnp.float32), "versus": jax.ShapeDtypeStruct((n * W, J.C), jnp.float32)}
net = jax.tree.map(same, net); tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam(), optax.add_decayed_weights(0.01)); opt = jax.tree.map(same, jax.eval_shape(tx.init, net))
T = int(sys.argv[5]); N = J.room(int(tokens))(T); part = lambda *s, t=jnp.int32: jax.ShapeDtypeStruct(s, t, sharding=J.PARTS)
b = {"ids": part(N, T), "mask": part(N, T), "seg": part(N, T), "last": part(N, 4), "real": part(N, 4, t=jnp.float32)}
def train(params, net, opt, b, target, weight, share, lr, key):
    loss = lambda net: (J.losses(J.scores(cfg, params, net, b, key), target, share) * weight).sum() / weight.sum()
    l, g = jax.value_and_grad(loss)(net); up, opt = tx.update(g, opt, net); return jax.tree.map(lambda p, u: p - lr * u, net, up), opt, l
f = jax.jit(train, donate_argnums=(1, 2), out_shardings=J.SAME); t = time.time()
c = f.lower(p, net, opt, b, part(N, 4), part(N, 4, t=jnp.float32), part(N, 4, J.C, t=jnp.float32), jnp.float32(1e-4), jax.eval_shape(lambda: jax.random.key(0))).compile(); m = c.memory_analysis()
print(f"{name:12s} {keep:>2s} layers, {split} chip(s) per copy, {N:3d} rows x {T}: weights {m.argument_size_in_bytes / 1e9:5.1f} GB + work {m.temp_size_in_bytes / 1e9:5.1f} GB = {(m.argument_size_in_bytes + m.temp_size_in_bytes) / 1e9:5.1f} GB per chip (compiled in {time.time() - t:.0f} s)", flush=True)

"""Do the GPU imitator and the TPU imitator give the same scores and the same gradients? Then a rehearsal of the whole TPU training.
Runs on a free CPU that pretends to be several TPU chips."""
import os, subprocess, sys
import numpy as np

import resumable


def compare():
    import torch
    from torch.nn import functional as F
    import jax, jax.numpy as jnp
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import groups as G, imitator as I, imitator_jax as M, qwen3_jax as Q, tpu, validate as V
    folder = snapshot_download("Qwen/Qwen3-0.6B-Base"); tok = AutoTokenizer.from_pretrained(folder); _, text, y, _ = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X = G.tokenise(tok, text, 383); print("chips", dict(tpu.MESH.shape))
    common, habit = G.habits(np.concatenate(X), np.r_[0, np.cumsum([len(x) for x in X])], y, np.ones(len(y))); torch.manual_seed(0); net = I.Shifts(folder, common, habit).float().train()
    with torch.no_grad():  # random weights everywhere, so that every part has an effect
        for k, p in net.named_parameters():
            if p.requires_grad and p.abs().max() == 0: p.normal_(0, 0.01)
    rows = np.array(sorted(range(200), key=lambda i: len(X[i]))[100:108]); T = max(len(X[i]) for i in rows) + 1; ids, mask = torch.full((len(rows), T), 151643), torch.zeros(len(rows), T, dtype=torch.bool); target = torch.as_tensor(y[rows])
    for r, i in enumerate(rows): ids[r, 1:len(X[i]) + 1] = torch.as_tensor(X[i]); mask[r, 1:len(X[i]) + 1] = True
    lp, row, _ = net(ids, mask); s = net.verdict(lp, row, len(rows)); own = lp.gather(1, target[row][:, None])[:, 0]; l = F.cross_entropy(s, target) - (own / torch.bincount(row, minlength=len(rows))[row]).sum() / len(rows); l.backward()
    lp, row, s = lp.detach().numpy(), row.numpy(), s.detach().numpy(); D, L = M.DEPTHS, net.lm.config.num_hidden_layers; assert net.depths == [L // D * k for k in range(1, D + 1)], net.depths
    from predict import JAX as names
    mine, grads = ({k: f(p).detach().numpy() for k, p in net.named_parameters() if p.requires_grad} for f in (lambda p: p, lambda p: p.grad))

    def tree(p):
        stack = lambda name: jnp.stack([jnp.asarray(p[f"norms.{i}.{name}"]) for i in range(D)])
        return {"lora": {k: {w: jnp.stack([jnp.asarray(p[f"lm.model.layers.{i}.{n}.{w}"].T) for i in range(L)]) for w in "ab"} for k, n in names.items()}, "gain": stack("weight"), "bias": stack("bias"), "mix1": jnp.asarray(p["mix.0.weight"].T.reshape(D, -1, 512)),
                "mix1b": jnp.asarray(p["mix.0.bias"]), "mix2": jnp.asarray(p["mix.2.weight"].T), "mix2b": jnp.asarray(p["mix.2.bias"]), **{k: jnp.asarray(p[k]) for k in ("turn", "habit", "heat", "base")}}
    other, want, slot = jax.device_put(tree(mine), tpu.SAME), tree(grads), np.full(151936, -1); slot[common] = np.arange(len(common))
    b = M.arrays(X, rows, slot, 151643); N = len(b["ids"]); b["author"], b["weight"] = np.zeros(N, np.int32), np.zeros(N, np.float32); b["author"][:len(rows)], b["weight"][:len(rows)] = y[rows], 1; b = jax.device_put(b, tpu.PARTS)

    def look(int8):
        cfg, params = Q.load(folder, jnp.float32, None, int8, Q.placement(tpu.MESH), head=True); params = M.ready(params, common); e = np.asarray(jax.jit(lambda p, n: M.evidence(cfg, p, n, b))(params, other))
        l, g = jax.jit(jax.value_and_grad(lambda n, p: M.loss(cfg, p, n, b)))(other, params); near = lambda a, w: float((a * w).sum() / (jnp.linalg.norm(a.ravel()) * jnp.linalg.norm(w.ravel())))
        return np.concatenate([e[r, :len(X[i])] for r, i in enumerate(rows)]), np.asarray(M.verdict(other, e))[:len(rows)], float(l), min(jax.tree.leaves(jax.tree.map(near, g, want)))
    for int8 in (False, True):
        e, v, l2, near = look(int8); gap = np.abs(e - lp).max(); print(f"{'8-bit weights' if int8 else 'same weights'}: words differ by at most {gap:.5f} (typical size {np.abs(lp).mean():.2f}), passages by {np.abs(v - s).max():.4f}, loss {l2:.4f} against {l.item():.4f}, lowest gradient similarity {near:.6f}", flush=True)
        assert int8 or (gap < 0.02 and near > 0.999), "the two versions differ"
    tpu.keep("/tmp/imitator.npz", other); back = I.from_tpu("/tmp/imitator.npz"); assert set(back) == set(mine), sorted(set(back) ^ set(mine))[:5]
    print("TPU weights converted for the GPU: largest difference", max(float(np.abs(back[k].numpy() - mine[k]).max()) for k in mine)); print("MATCH", flush=True)


if os.environ.get("COMPARE"): compare(); sys.exit()
from rehearsal import rehearse
run = resumable.Run(); e = dict(os.environ, COMPARE="1", JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4", NTL_SPLIT="2", NTL_DEPTHS="7", NTL_TOKENS="1024")
p = subprocess.Popen([sys.executable, "-u", __file__], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # a process of its own: a crash inside JAX shows its message instead of silently ending the notebook
for line in p.stdout: print(line, end="", flush=True)
assert p.wait() == 0, f"the check ended with exit code {p.returncode}"
rehearse("imitator_jax", 8, NTL_DEPTHS="4", NTL_WORDS="2048"); run.finish()

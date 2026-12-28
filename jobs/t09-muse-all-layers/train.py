"""All 40 layers of Muse Glimmer 30B in 8 bits against the original, one layer after the other on a free CPU. Also: do any numbers get too large for 16 bits, and does the training fit on a TPU?"""
import os, subprocess, sys
import json, time
import numpy as np
import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as M
from safetensors import safe_open
from torch.overrides import TorchFunctionMode
from transformers import AutoConfig

import groups as G
import packed as K
import qwen3_jax as Q
import reader_jax as J
import resumable
import validate as V

t0, N, NAME, OUT = time.time(), 40, "meta-models/Muse-Glimmer-1.5-30B", "/tmp/muse"; say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); run, num = resumable.Run(), torch.from_numpy

# ---- memory of one training step on eight chips, compiled without weights
here = os.path.dirname(os.path.abspath(J.__file__)); clean = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "JAX_PLATFORMS")}
for split, tokens, length in ((4, 8192, 512), (4, 8192, 1664), (2, 4096, 512), (4, 4096, 512)):
    r = subprocess.run([sys.executable, os.path.join(here, "fit.py"), "muse-30b", str(split), "40", str(tokens), str(length)], capture_output=True, text=True, env=clean | {"PYTHONPATH": here}); say(r.stdout.strip() or r.stderr[-900:])

# ---- all layers
real = J.fetch(NAME, N); say("downloaded", round(sum(os.path.getsize(os.path.join(real, x)) for x in os.listdir(real)) / 1e9, 1), "GB to", real); Q.pack(real, OUT, N); say("packed", round(sum(os.path.getsize(os.path.join(OUT, x)) for x in os.listdir(OUT)) / 1e9, 1), "GB")
tok = G.tokenizer(real); _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X, lay = G.tokenise(tok, text), G.Layout(tok)
batch = [np.array([0, 5]), np.array([900]), np.array([2000, 2001])]; X = [x[:90] for x in X]; ids, mask, *_ = lay.arrays(X, batch); T = ids.shape[1]; ids, mask = num(ids), num(mask); say("rows", ids.shape, "words", int(mask.sum()))
c = AutoConfig.from_pretrained(real); c = getattr(c, "text_config", c); c._attn_implementation = "eager"; where = json.load(open(os.path.join(real, "model.safetensors.index.json")))["weight_map"]; pre = "model.language_model."
get = lambda k: safe_open(os.path.join(real, where[pre + k]), "pt").get_tensor(pre + k).float()
E = safe_open(os.path.join(real, where[pre + "embed_tokens.weight"]), "pt").get_slice(pre + "embed_tokens.weight")
rows, back = np.unique(ids.numpy(), return_inverse=True); e = torch.stack([E[int(i)].float() for i in rows])[num(back.reshape(ids.shape))]; theirs = M.MuseGlimmerRMSNorm(eps=c.rms_norm_eps, with_scale=False)(e)
files = {f[:-4]: np.load(os.path.join(OUT, f), mmap_mode="r") for f in os.listdir(OUT) if f.endswith(".npy")}; mine = num(np.array(files["emb"][ids.numpy()], np.float32)); say("word vectors, largest difference", float((mine - theirs).abs().max()))
lm = K.Layers.__new__(K.Layers); lm.cfg, lm.scale = json.load(open(os.path.join(OUT, "config.json"))), 2.0; D = c.head_dim; see = mask[:, None, None, :].bool()
ang = torch.arange(T)[:, None] / 500000.0 ** (torch.arange(0, D, 2) / D); ang = torch.cat([ang, ang], -1); cos, sin = ang.cos()[None, :, None], ang.sin()[None, :, None]; low = torch.zeros(len(ids), 1, T, T).masked_fill(~see, torch.finfo(torch.float32).min); at = M.MuseGlimmerTextRotaryEmbedding(c)(theirs, torch.arange(T)[None])


class Largest(TorchFunctionMode):
    """Remembers the largest number that any step of the calculation produced."""
    top, on = {}, True

    def __torch_function__(self, f, types, args=(), kwargs=None):
        r = f(*args, **(kwargs or {}))
        if self.on and isinstance(r, torch.Tensor) and r.is_floating_point() and r.numel() > 1: n = getattr(f, "__name__", str(f)); self.top[n] = max(self.top.get(n, 0.0), float(r.detach().abs().max()))
        return r


def norm(*a, f=K.rms):  # calculates with 32 bits inside, only its result counts
    Largest.on = False; r = f(*a); Largest.on = True; return r * 1.0


K.rms = norm
for i in range(N):
    with torch.no_grad():
        with torch.device("meta"): layer = M.MuseGlimmerTextDecoderLayer(c, i)
        layer.load_state_dict({k: get(f"layers.{i}.{k}") for k in layer.state_dict()}, strict=True, assign=True)
        theirs = layer(theirs, position_embeddings=at if c.layer_rope_theta[i] else None, attention_mask=low); theirs = theirs[0] if isinstance(theirs, tuple) else theirs; del layer
        p = {k: num(np.array(files[k][i], np.float32)) for k in ("n1", "n2", "p1", "p2")} | {"turn": bool(files["turn"][i])}
        for k in K.BIG: w = num(np.array(files[k][i])); p[k] = (w, num(np.array(files[k + "_size"][i][0], np.float32)), torch.zeros(w.shape[0], 1), torch.zeros(1, w.shape[1]))
        Largest.top = {}
        with Largest(): mine = lm.layer(mine, p, see, cos, sin)
        a, b = mine[mask.bool()].double(), theirs[mask.bool()].double(); s = torch.nn.functional.cosine_similarity(a, b); top = {k: round(v, 1) for k, v in Largest.top.items() if v > 2000}
    say(f"layer {i + 1:2d}: similarity at least {s.min():.5f}, average {s.mean():.5f}; largest state {b.abs().max():.0f}; numbers above 2,000 on the way: {top}"); assert s.mean() > 0.9, "the versions differ"; assert max([0, *top.values()]) < 60000, "too large for 16 bits"
print("MATCH"); run.finish()

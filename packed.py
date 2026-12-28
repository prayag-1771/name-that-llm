"""Runs readers and imitators trained on a TPU (reader_jax.py, imitator_jax.py) on GPUs, offline.

The frozen weights stay in the 8-bit form they had in training, so a 14B model fits on one T4 and a 24B model on two.
qwen3_jax.pack() writes them once; nothing else of the original model is needed.
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

BIG = ("q", "k", "v", "o", "gate", "up", "down", "ag")  # the last one only in Muse Glimmer
SMALL = ("n1", "n2", "qn", "kn", "qb", "kb", "vb", "p1", "p2")


def is_packed(folder):
    return os.path.exists(os.path.join(folder, "gate_size.npy"))


def read_ahead(folder, readers=16, block=8 << 20):
    """Reads all files once, in large blocks and with many readers, so that they lie in the memory of the machine when they are needed. Without this they come in
    tiny pieces, one after the other: on a slow input drive the 15 GB of Phi-4 took 33 minutes. Nothing happens if there is not enough free memory."""
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".npy")]; size = sum(map(os.path.getsize, files)); t = time.time()
    try: free = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    except OSError: free = 0  # not Linux
    if free < 1.25 * size: return None

    def job(piece):
        with open(piece[0], "rb", buffering=0) as f:  # opened for every block, so no reader waits for another one
            f.seek(piece[1]); left, got = block, True
            while left > 0 and got: got = len(f.read(left)); left -= got
    with ThreadPoolExecutor(readers) as pool: list(pool.map(job, [(f, a) for f in files for a in range(0, os.path.getsize(f), block)]))
    print(f"read ahead: {size / 1e9:.1f} GB in {time.time() - t:.0f} s", flush=True); return size


def rms(x, w, eps):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Layers:
    """The layers of a model with their trained changes. devs: the GPUs that share them."""

    def __init__(self, folder, weights, devs, dtype=None, scale=2.0):
        dtype = dtype or (torch.float16 if "cuda" in str(devs[0]) else torch.float32); self.cfg, self.scale, self.dtype, self.end = json.load(open(os.path.join(folder, "config.json"))), scale, dtype, torch.device(devs[-1])
        read_ahead(folder); n = self.cfg["num_hidden_layers"]; file = lambda k: os.path.join(folder, k + ".npy")
        load, put = lambda k: np.load(file(k), mmap_mode="r"), lambda a, d, t=dtype: torch.from_numpy(np.array(a)).to(d, t)
        self.emb, self.layers = put(load("emb"), devs[0]), []; small, self.big = ([k for k in ks if os.path.exists(file(k))] for ks in (SMALL, BIG)); big = self.big
        parts = {k: load(k) for k in [*big, *(k + "_size" for k in big), *small]}; turn = np.load(file("turn")) if os.path.exists(file("turn")) else np.ones(n)
        for i in range(n):
            d = devs[i * len(devs) // n]
            self.layers.append((torch.device(d), {**{k: put(parts[k][i], d) for k in small}, "turn": bool(turn[i]), **{k: (put(parts[k][i], d, torch.int8), put(parts[k + "_size"][i][0], d)) for k in big}}))
        self.extra = lambda k, t=dtype: put(load(k), devs[-1], t) if os.path.exists(file(k)) else None; self.learned(weights)

    def learned(self, weights):
        """Takes over the trained part from a file. It can be exchanged at any time, the frozen part stays loaded."""
        z = np.load(weights); z = {k: z[k] for k in z.files}; self.trained = lambda k: torch.from_numpy(np.array(z[f"['{k}']"])).to(self.end, torch.float32)
        for i, (d, p) in enumerate(self.layers):
            for k in self.big: p[k] = (*p[k][:2], *(torch.from_numpy(np.array(z[f"['lora']['{k}']['{w}']"][i])).to(d, self.dtype) for w in "ab"))

    def layer(self, x, p, see, cos, sin):
        c, eps, low = self.cfg, self.cfg["rms_norm_eps"], 1 / 64  # the products with the 8-bit weights reach 500,000 in Phi-4, but 16-bit numbers end at 65,504
        B, T, W = x.shape; H, KV = c["num_attention_heads"], c["num_key_value_heads"]; D = c.get("head_dim") or W // H

        def lin(k, v):
            w, size, a, b = p[k]; y = ((v * low) @ w.to(v.dtype)) * (size / low)
            return (y + p[k + "b"] if k + "b" in p else y) + ((v @ a) @ b) * self.scale
        h = rms(x, p["n1"], eps); q, k, v = lin("q", h).view(B, T, H, D), lin("k", h).view(B, T, KV, D), lin("v", h).view(B, T, KV, D)
        if "qn" in p:
            q, k = rms(q, p["qn"], eps), rms(k, p["kn"], eps)
        if c.get("qk_scale_factor"):
            q, k = rms(q, c["qk_scale_factor"], eps), rms(k, 1, eps)
        if p["turn"]: q, k = rope(q, cos, sin), rope(k, cos, sin)
        q, k, v = (t.transpose(1, 2) for t in (q, k.repeat_interleave(H // KV, 2), v.repeat_interleave(H // KV, 2)))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=see, is_causal=see is None).transpose(1, 2).reshape(B, T, H * D)
        if "ag" in p:  # Muse: the norm after each half does not care about the size of its input, and 16-bit numbers overflow less if that is small
            x = x + rms(lin("o", y * torch.sigmoid(lin("ag", h)) / 64), p["p1"], c["post_norm_eps"] / 64 ** 2); h = rms(x, p["n2"], eps)
            return x + rms(lin("down", F.silu(lin("gate", h)) * (lin("up", h) / 64)), p["p2"], c["post_norm_eps"] / 64 ** 2)
        x = x + lin("o", y); h = rms(x, p["n2"], eps)
        return x + lin("down", F.silu(lin("gate", h)) * lin("up", h))

    def walk(self, ids, mask=None):
        """Number and states of every layer, one after the other. mask: the real words; without it, every word sees only what stands before it."""
        c, T = self.cfg, ids.shape[1]; D = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]; theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        ang = torch.arange(T)[:, None] / theta ** (torch.arange(0, D, 2) / D); ang = torch.cat([ang, ang], -1); x, now = self.emb[ids.to(self.emb.device)], None
        for i, (d, p) in enumerate(self.layers, 1):
            if d != now:
                now = d; x = x.to(d); see = None if mask is None else mask.to(d)[:, None, None, :].bool(); cos, sin = (f(ang)[None, :, None].to(d, self.dtype) for f in (torch.cos, torch.sin))
            x = self.layer(x, p, see, cos, sin); yield i, x


class Language(Layers):
    """The model of an imitator, used by Shifts in imitator.py: states after the chosen layers, and scores for the next word."""

    def __init__(self, folder, weights, devs, **k):
        super().__init__(folder, weights, devs, **k); self.model, self.config, self.norm = self, SimpleNamespace(**self.cfg), self.extra("norm")
        W = self.extra("head"); self.lm_head = SimpleNamespace(weight=self.emb.to(self.end) if W is None else W)

    def states(self, ids, depths):
        out = [x.to(self.end) for i, x in self.walk(ids) if i in depths]; return out, rms(out[-1], self.norm, self.cfg["rms_norm_eps"])


class Packed(Layers):
    """Called like Reader in reader.py, with the same scores."""

    def __init__(self, folder, weights, devs, taps=8, **k):
        super().__init__(folder, weights, devs, **k); self.taps = taps

    def learned(self, weights):
        super().learned(weights); self.head = {k: self.trained(k) for k in ("gain", "bias", "alone", "out", "versus")}

    @torch.no_grad()
    def __call__(self, ids, mask, seg, last, grp):
        """Scores, passages x 18. The arguments are those of groups.Layout.arrays, as tensors."""
        P, B, end, feats = len(last), len(ids), self.end, []
        for i, x in self.walk(ids, mask):
            if i % (len(self.layers) // self.taps) == 0:
                s, h = seg.to(x.device).flatten(), x.flatten(0, 1).float(); mean = torch.zeros(P + 1, h.shape[1], device=h.device).index_add(0, s, h)[1:] / torch.bincount(s, minlength=P + 1)[1:, None].clamp(min=1)
                feats += [mean.to(end), h[last.to(h.device)].to(end)]
        f = torch.stack(feats); f = F.layer_norm(f, f.shape[-1:], eps=1e-5) * self.head["gain"][:, None] + self.head["bias"][:, None]
        f = f.transpose(0, 1).flatten(1) * 0.25; grp = grp.to(end)
        centre = torch.zeros(B, f.shape[1], device=end).index_add(0, grp, f) / torch.bincount(grp, minlength=B)[:, None].clamp(min=1)
        return f @ self.head["alone"] + self.head["out"] + (f - centre[grp]) @ self.head["versus"]

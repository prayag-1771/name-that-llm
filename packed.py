"""Runs readers trained by reader_jax.py on GPUs, offline.

The frozen weights stay in the 8-bit form they had in training, so a 14B model fits on one T4 and a 24B model on two.
qwen3_jax.pack() writes them once; nothing else of the original model is needed.
"""
import json, os
import numpy as np
import torch
from torch.nn import functional as F

BIG = ("q", "k", "v", "o", "gate", "up", "down")


def is_packed(folder):
    return os.path.exists(os.path.join(folder, "gate_size.npy"))


def rms(x, w, eps):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Packed:
    """Called like Reader in reader.py, with the same scores. devs: the GPUs that share the layers of this copy."""

    def __init__(self, folder, weights, devs, dtype=None, scale=2.0, taps=8):
        dtype = dtype or (torch.float16 if "cuda" in str(devs[0]) else torch.float32); self.cfg, self.scale, self.taps, self.dtype = json.load(open(os.path.join(folder, "config.json"))), scale, taps, dtype
        n = self.cfg["num_hidden_layers"]; z = np.load(weights); z = {k: z[k] for k in z.files}; file = lambda k: os.path.join(folder, k + ".npy")
        load, put = lambda k: np.load(file(k), mmap_mode="r"), lambda a, d, t=dtype: torch.from_numpy(np.array(a)).to(d, t)
        self.emb, self.layers = put(load("emb"), devs[0]), []; small = [k for k in ("n1", "n2", "qn", "kn", "qb", "kb", "vb") if os.path.exists(file(k))]
        parts = {k: load(k) for k in [*BIG, *(k + "_size" for k in BIG), *small]}
        for i in range(n):
            d = devs[i * len(devs) // n]
            self.layers.append((torch.device(d), {**{k: put(parts[k][i], d) for k in small}, **{k: (put(parts[k][i], d, torch.int8), put(parts[k + "_size"][i][0], d), put(z[f"['lora']['{k}']['a']"][i], d), put(z[f"['lora']['{k}']['b']"][i], d)) for k in BIG}}))
        self.head = {k: put(z[f"['{k}']"], devs[-1], torch.float32) for k in ("gain", "bias", "alone", "out", "versus")}

    def layer(self, x, p, see, cos, sin):
        c, eps = self.cfg, self.cfg["rms_norm_eps"]; B, T, W = x.shape; H, KV = c["num_attention_heads"], c["num_key_value_heads"]; D = c.get("head_dim") or W // H

        def lin(k, v):
            w, size, a, b = p[k]; y = (v @ w.to(v.dtype)) * size
            return (y + p[k + "b"] if k + "b" in p else y) + ((v @ a) @ b) * self.scale
        h = rms(x, p["n1"], eps); q, k, v = lin("q", h).view(B, T, H, D), lin("k", h).view(B, T, KV, D), lin("v", h).view(B, T, KV, D)
        if "qn" in p:
            q, k = rms(q, p["qn"], eps), rms(k, p["kn"], eps)
        q, k, v = (t.transpose(1, 2) for t in (rope(q, cos, sin), rope(k, cos, sin).repeat_interleave(H // KV, 2), v.repeat_interleave(H // KV, 2)))
        x = x + lin("o", F.scaled_dot_product_attention(q, k, v, attn_mask=see).transpose(1, 2).reshape(B, T, H * D))
        h = rms(x, p["n2"], eps)
        return x + lin("down", F.silu(lin("gate", h)) * lin("up", h))

    @torch.no_grad()
    def __call__(self, ids, mask, seg, last, grp):
        """Scores, passages x 18. The arguments are those of groups.Layout.arrays, as tensors."""
        c, P, (B, T) = self.cfg, len(last), ids.shape; D = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]; theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        ang = torch.arange(T)[:, None] / theta ** (torch.arange(0, D, 2) / D); ang = torch.cat([ang, ang], -1); end = self.head["out"].device
        x, now, feats = self.emb[ids.to(self.emb.device)], None, []
        for i, (d, p) in enumerate(self.layers, 1):
            if d != now:
                now = d; x = x.to(d); see = mask.to(d)[:, None, None, :].bool(); cos, sin = (f(ang)[None, :, None].to(d, self.dtype) for f in (torch.cos, torch.sin)); s, at = seg.to(d).flatten(), last.to(d)
            x = self.layer(x, p, see, cos, sin)
            if i % (len(self.layers) // self.taps) == 0:
                h = x.flatten(0, 1).float(); mean = torch.zeros(P + 1, h.shape[1], device=d).index_add(0, s, h)[1:] / torch.bincount(s, minlength=P + 1)[1:, None].clamp(min=1)
                feats += [mean.to(end), h[at].to(end)]
        f = torch.stack(feats); f = F.layer_norm(f, f.shape[-1:], eps=1e-5) * self.head["gain"][:, None] + self.head["bias"][:, None]
        f = f.transpose(0, 1).flatten(1) * 0.25; grp = grp.to(end)
        centre = torch.zeros(B, f.shape[1], device=end).index_add(0, grp, f) / torch.bincount(grp, minlength=B)[:, None].clamp(min=1)
        return f @ self.head["alone"] + self.head["out"] + (f - centre[grp]) @ self.head["versus"]

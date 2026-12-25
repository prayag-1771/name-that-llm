"""Language models that imitate the authors.

A reader looks at a finished passage and names its author. An imitator learns to write like every author instead, and asks
under whose name a passage is most likely. There are two ways to build one:

Names    The passage is read once per author, after a line with the author's name. The published imitators work this way.
Shifts   The passage is read once. The language model gives its usual scores for every next word, and a small trained part
         shifts them for every author. All 18 authors cost hardly more than one.

Both learn in two ways at once: to predict the next word of the true author, and to make the passage more likely under
the true author than under the others.
"""
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

import validate as V
from groups import habits
from reader import Lora, TARGETS

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
PLACES, DEPTHS, CHUNK = env("PLACES", 64), env("DEPTHS", 8), env("CHUNK", 256)  # size of the part that shifts scores; layers it looks at; words worked on at a time
C = len(V.LABELS)


def language_model(folder):
    lm = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16, attn_implementation="sdpa").requires_grad_(False)
    for m in list(lm.model.layers.modules()):
        for name, child in list(m.named_children()):
            if name in TARGETS: setattr(m, name, Lora(child))
    return lm


def states(lm, ids, depths=()):
    """States after the chosen layers, and the final ones. Every word sees only what stands before it, so padding on the right does no harm."""
    x = lm.embed_tokens(ids); pos = torch.arange(ids.shape[1], device=ids.device)[None]; turn, out = lm.rotary_emb(x, pos), []

    def run(layer, x):
        y = layer(x, attention_mask=None, position_ids=pos, position_embeddings=turn); return y[0] if isinstance(y, tuple) else y
    for n, layer in enumerate(lm.layers, 1):
        x = checkpoint(run, layer, x, use_reentrant=False, preserve_rng_state=False) if lm.training and env("CKPT", 0) else run(layer, x)
        if n in depths: out.append(x)
    return out, lm.norm(x)


def in_parts(f, *t):
    """Runs f on a few words at a time and forgets what can be computed again, because scores for the whole vocabulary are large."""
    part = lambda *p: checkpoint(f, *p, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else f(*p)
    return torch.cat([part(*p) for p in zip(*(a.split(CHUNK) for a in t))])


class Shifts(nn.Module):
    """One read for all authors. pooled: also classify the passage from the average state, as a reader does."""

    def __init__(self, folder, common, habit, pooled=False):
        super().__init__()
        self.lm = language_model(folder); cfg = self.lm.config; d, n = cfg.hidden_size, cfg.num_hidden_layers; W = self.lm.lm_head.weight
        self.depths = sorted({max(1, round(n * k / DEPTHS)) for k in range(1, DEPTHS + 1)}); m = len(self.depths)
        slot = torch.full((W.shape[0],), -1); slot[torch.as_tensor(common)] = torch.arange(len(common))
        self.register_buffer("common", torch.as_tensor(common)); self.register_buffer("slot", slot); self.register_buffer("words", F.normalize(W[self.common].float(), dim=1))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(m)); self.mix = nn.Sequential(nn.Linear(m * d, 512), nn.GELU(), nn.Linear(512, PLACES))
        self.turn = nn.Parameter(torch.zeros(C, d, PLACES)); self.habit = nn.Parameter(torch.as_tensor(habit, dtype=torch.float32) / 10)  # tenfold steps for single words
        self.heat, self.base = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.zeros(C)); self.alone = nn.Linear(2 * m * d, C) if pooled else None
        if pooled: nn.init.zeros_(self.alone.weight)

    def forward(self, ids, mask):
        """ids start with one neutral token. Returns the log-probability of every real word under every author, its row, and the pooled scores."""
        taps, h = states(self.lm.model, ids, self.depths); real = mask[:, 1:]; row, x = real.nonzero()[:, 0], ids[:, 1:][real]; W = self.lm.lm_head.weight
        f = torch.cat([norm(t[:, :-1][real].float()) for norm, t in zip(self.norms, taps)], 1); table = (self.words @ self.turn).flatten(0, 1); habit = self.habit * 10

        def shift(h, g, x, s):
            z = F.linear(h, W).float(); some = z[:, self.common]; d = (g @ table.T).view(len(g), C, -1) + habit
            whole = z.logsumexp(1); rest = whole + torch.log1p(-(some.logsumexp(1) - whole).exp().clamp(max=1 - 1e-5))  # rare words are never shifted
            own = d.gather(2, s.clamp(0)[:, None, None].expand(-1, C, 1))[..., 0] * (s >= 0)[:, None]
            return z.gather(1, x[:, None]) + own - torch.logaddexp((some[:, None] + d).logsumexp(2), rest[:, None])
        lp, pooled = in_parts(shift, h[:, :-1][real], self.mix(f), x, self.slot[x]), None
        if self.alone:
            n = torch.bincount(row, minlength=len(ids))[:, None]; mean = torch.zeros(len(ids), f.shape[1], device=f.device).index_add(0, row, f) / n
            pooled = self.alone(F.dropout(torch.cat([mean, f[n[:, 0].cumsum(0) - 1]], 1) * 0.25, 0.1, self.training))
        return lp, row, pooled

    def verdict(self, lp, row, n):
        """Scores of the passages: the evidence of all words, cooled down because words are not independent, and one constant per author."""
        return torch.zeros(n, C, device=lp.device).index_add(0, row, lp) * 0.3 * (10 * self.heat).exp() + 10 * self.base


def from_tpu(path):
    """Trained weights of imitator_jax.py by the names of Shifts. There, layers are stacked and matrices lie on their side."""
    from predict import JAX
    z = np.load(path); num = lambda k: torch.from_numpy(np.array(z[k], np.float32)); part = lambda k: num(f"['{k}']")
    out = {f"lm.model.layers.{n}.{name}.{w}": m.T for k, name in JAX.items() for w in "ab" for n, m in enumerate(num(f"['lora']['{k}']['{w}']"))}
    for n, (g, b) in enumerate(zip(part("gain"), part("bias"))): out[f"norms.{n}.weight"], out[f"norms.{n}.bias"] = g, b
    return {**out, "mix.0.weight": part("mix1").flatten(0, 1).T, "mix.0.bias": part("mix1b"), "mix.2.weight": part("mix2").T, "mix.2.bias": part("mix2b"), **{k: part(k) for k in ("turn", "habit", "heat", "base")}}


class Names(nn.Module):
    """The published way: every row of a batch is one passage after one author's name."""

    def __init__(self, folder):
        super().__init__(); self.lm = language_model(folder); self.heat, self.base = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.zeros(C))

    def forward(self, ids, mask):
        """mask: 1 for the words of the passage. Returns the log-probability of every one of them, and its row."""
        h, real, W = states(self.lm.model, ids)[1], mask[:, 1:], self.lm.lm_head.weight
        score = lambda h, x: F.linear(h, W).float().log_softmax(1).gather(1, x[:, None])[:, 0]
        return in_parts(score, h[:, :-1][real], ids[:, 1:][real]), real.nonzero()[:, 0]

    def verdict(self, lp, row, who):
        return torch.zeros(len(who), device=lp.device).index_add(0, row, lp) * 0.3 * (10 * self.heat).exp() + 10 * self.base[who]

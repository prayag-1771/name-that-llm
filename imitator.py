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

import gpu
import groups as G
import reader
import validate as V
from groups import habits
from reader import Lora, TARGETS, fused_norms

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
PLACES, DEPTHS, CHUNK = env("PLACES", 64), env("DEPTHS", 8), env("CHUNK", 256)  # size of the part that shifts scores; layers it looks at; words worked on at a time
TOKENS, STEP, CKPT = env("TOKENS", 1024), env("STEP", 2048), env("CKPT", 0)  # padded word pieces in one batch, as many as fit into memory, and per GPU in one training step; layers recomputed to save memory
COMPILE = env("COMPILE", 0)  # 1: turn the layers into faster code first, which takes a few minutes; not together with recomputed layers, see gpu.py
IMITATE = env("IMITATE", 1.0)  # weight of predicting the next word against picking the author
SHARP = env("SHARP", 0)  # 1: authors may also differ in how closely they follow what the language model expects
INSIDE = env("INSIDE", 0)  # 1: only models of the same company are rivals
PIECES = env("PIECES", 1)  # above 1: the author must also be found from every one of so many pieces of a passage
C = len(V.LABELS)


def language_model(folder):
    lm = fused_norms(AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16, attn_implementation="sdpa")).requires_grad_(False)
    for m in list(lm.model.layers.modules()):
        for name, child in list(m.named_children()):
            if name in TARGETS: setattr(m, name, Lora(child))
    return lm


def states(lm, ids, depths=()):
    """States after the chosen layers, and the final ones. Every word sees only what stands before it, so padding on the right does no harm."""
    if hasattr(lm, "states"): return lm.states(ids, depths)  # a model in 8 bits, see packed.py
    x = lm.embed_tokens(ids); pos = torch.arange(ids.shape[1], device=ids.device)[None]; turn, out = lm.rotary_emb(x, pos), []

    def run(layer, x):
        y = layer(x, attention_mask=None, position_ids=pos, position_embeddings=turn); return y[0] if isinstance(y, tuple) else y
    for n, layer in enumerate(lm.layers, 1):
        x = checkpoint(run, layer, x, use_reentrant=False, preserve_rng_state=False) if lm.training and n <= CKPT else run(layer, x)
        if n in depths: out.append(x)
    return out, lm.norm(x)


def in_parts(f, *t):
    """Runs f on a few words at a time and forgets what can be computed again, because scores for the whole vocabulary are large."""
    part = lambda *p: checkpoint(f, *p, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else f(*p)
    return torch.cat([part(*p) for p in zip(*(a.split(CHUNK) for a in t))])


class Shifts(nn.Module):
    """One read for all authors. Only common words are shifted. Words that never occur in the passages are left out of the calculation, which saves two thirds of the vocabulary."""

    def __init__(self, folder, common, habit, seen=None, depths=DEPTHS, places=PLACES, sharp=SHARP, warm=PIECES > 1):
        """folder: the original model, or a loaded one in 8 bits. seen: the words that occur; without it, the whole vocabulary counts."""
        super().__init__()
        self.lm = language_model(folder) if isinstance(folder, str) else folder; cfg = self.lm.config; d, n = cfg.hidden_size, cfg.num_hidden_layers; W = self.lm.lm_head.weight
        self.depths = sorted({max(1, round(n * k / depths)) for k in range(1, depths + 1)}); m = len(self.depths); common = np.asarray(common)
        use = torch.as_tensor(np.r_[common, np.setdiff1d(np.arange(len(W)) if seen is None else seen, common)]).to(W.device); slot = torch.full((len(W),), -1, device=W.device); slot[use] = torch.arange(len(use), device=W.device)
        self.register_buffer("slot", slot); self.register_buffer("head", W[use].detach()); self.register_buffer("size", self.head[:len(common)].float().norm(dim=1)); self.lm.lm_head = None  # head: the common words come first
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(m)); self.mix = nn.Sequential(nn.Linear(m * d, 512), nn.GELU(), nn.Linear(512, places))
        self.turn = nn.Parameter(torch.zeros(C, d, places)); self.habit = nn.Parameter(torch.as_tensor(habit, dtype=torch.float32) / 10)  # tenfold steps for single words
        self.heat, self.base = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.zeros(C)); self.warm = nn.Parameter(torch.tensor(0.05)) if warm else None  # warm: the heat for pieces of a passage, only needed in training
        self.sharp = nn.Linear(places, C) if sharp else None
        if sharp: nn.init.zeros_(self.sharp.weight); nn.init.zeros_(self.sharp.bias)

    def forward(self, ids, mask):
        """ids start with one neutral token. Returns the log-probability of every real word under every author, and its row."""
        row, j = mask[:, 1:].nonzero().T; at = row * ids.shape[1] + j; x, K = self.slot[ids.flatten()[at + 1]], len(self.size); taps, h = states(self.lm.model, ids, self.depths)
        g = self.mix(torch.cat([norm(t.flatten(0, 1)[at].float()) for norm, t in zip(self.norms, taps)], 1)); habit, places = self.habit * 10, g.shape[1]
        table = ((self.head[:K] @ self.turn.to(self.head.dtype).transpose(0, 1).flatten(1)).float() / self.size[:, None]).view(K, C, places).transpose(0, 1).contiguous(); wide = table.flatten(0, 1).T  # authors x common words x places
        i = x.clamp(0, K - 1); common = ((x >= 0) & (x < K))[:, None]; own = (torch.einsum("np,cnp->nc", g, table[:, i]) + habit[:, i].T) * common  # how much more likely every author makes the word that comes; rare words are never shifted

        def shift(h, g, x, i, common, own):
            z = F.linear(h, self.head).float().log_softmax(1); p = z[:, :K].exp(); rest = (1 - p.sum(1, keepdim=True)).clamp(min=1e-5); more = torch.addmm(habit.flatten(), g, wide).view(-1, C, K)  # the same for all common words
            if self.sharp is not None:
                a, r = self.sharp(g), rest.log(); more = torch.baddbmm(more, a[:, :, None], z[:, None, :K]); own = own + a * torch.where(common, z.gather(1, i[:, None]), r); rest = (r * (1 + a)).exp()
            return z.gather(1, x.clamp(min=0)[:, None]) * (x >= 0)[:, None] + own - (torch.bmm(more.exp_(), p[:, :, None])[..., 0] + rest).log()
        return in_parts(shift, h.flatten(0, 1)[at], g, x, i, common, own), row

    def verdict(self, lp, row, n, pieces=False):
        """Scores of the passages (or pieces): the evidence of all words, cooled down because words are not independent, and one constant per author."""
        return torch.zeros(n, C, device=lp.device).index_add(0, row, lp) * 0.3 * (10 * (self.warm if pieces else self.heat)).exp() + 10 * self.base


def losses(net, lp, row, t, imitate=IMITATE, inside=INSIDE, pieces=PIECES):
    """What Shifts has to get better at, for every passage: finding its author t, and predicting the author's next word."""
    n = len(t); size = torch.bincount(row, minlength=n); write = torch.zeros(n, device=lp.device).index_add(0, row, lp.gather(1, t[row][:, None])[:, 0]) / size  # mean per word
    family = torch.as_tensor(V.FAMILY, device=lp.device); others = -1e4 * (family != family[t][:, None]) if inside else torch.zeros(n, C, device=lp.device)
    out = F.cross_entropy(net.verdict(lp, row, n) + others, t, reduction="none") - imitate * write
    if pieces > 1:
        place = torch.arange(len(row), device=row.device) - (size.cumsum(0) - size)[row]; s = net.verdict(lp, row * pieces + place * pieces // size[row], n * pieces, True)
        out = out + F.cross_entropy(s + others.repeat_interleave(pieces, 0), t.repeat_interleave(pieces), reduction="none").view(n, pieces).mean(1)
    return out


def from_tpu(path):
    """Trained weights of imitator_jax.py by the names of Shifts. There, layers are stacked and matrices lie on their side."""
    from predict import JAX
    z = np.load(path); num = lambda k: torch.from_numpy(np.array(z[k], np.float32)); part = lambda k: num(f"['{k}']")
    out = {f"lm.model.layers.{n}.{name}.{w}": m.T for k, name in JAX.items() for w in "ab" for n, m in enumerate(num(f"['lora']['{k}']['{w}']"))}
    for n, (g, b) in enumerate(zip(part("gain"), part("bias"))): out[f"norms.{n}.weight"], out[f"norms.{n}.bias"] = g, b
    return {**out, "mix.0.weight": part("mix1").flatten(0, 1).T, "mix.0.bias": part("mix1b"), "mix.2.weight": part("mix2").T, "mix.2.bias": part("mix2b"), **{k: part(k) for k in ("turn", "habit", "heat", "base")}}


def trained(folder, weights, words, devs):
    """A finished Shifts for reading. folder: the original model, or its 8-bit form, which several GPUs (devs) can share.
    weights: .pt from a GPU or .npz from a TPU; words: words.npz of the same training."""
    z = np.load(words); state = from_tpu(weights) if str(weights).endswith(".npz") else torch.load(weights, map_location="cpu"); import packed
    if packed.is_packed(folder): folder, state = packed.Language(folder, weights, devs), {k: v for k, v in state.items() if not k.startswith("lm.")}
    else: reader.RANK = reader.rank_of(state)
    state.pop("warm", None); net = Shifts(folder, z["common"], z["habit"], z["seen"] if "seen" in z else None, sum(k.startswith("norms.") for k in state) // 2, state["turn"].shape[2], "sharp.weight" in state, False); mine = {k: p for k, p in net.named_parameters() if p.requires_grad}
    assert set(mine) == set(state), "these weights belong to another imitator"
    with torch.no_grad():
        for k, p in mine.items(): p.copy_(state[k])
    return net.to(devs[-1]).eval()


def plan(X, rows, tokens, parts=1, seed=0):
    """Passages of similar length together, `parts` batches for every step."""
    return [[np.concatenate(b) for b in m] for m in G.steps([[np.array([i]) for i in rows]], lambda s: 1 + len(X[s[0]]), tokens, parts, np.random.default_rng(seed))]


def batch(X, rows, end, dev):
    """Every row is a neutral token and a passage. Returns the word pieces, and which of them belong to the passage."""
    ids = np.full((len(rows), 1 + max(len(X[i]) for i in rows)), end, np.int64); mask = np.zeros(ids.shape, bool)
    for r, i in enumerate(rows): ids[r, 1:len(X[i]) + 1] = X[i]; mask[r, 1:len(X[i]) + 1] = True
    return [torch.from_numpy(a).to(dev) for a in (ids, mask)]


@torch.no_grad()
def read(net, X, rows, end, out, words=None):
    """Reads one batch. out: gets the log-probabilities of the authors. words: gets how much better each author explains each word than the average author."""
    lp, row = net(*batch(X, rows, end, net.heat.device)); out[rows] = net.verdict(lp, row, len(rows)).log_softmax(1).cpu().numpy()
    if words is not None: d = (lp - lp.mean(1, keepdim=True)).half().cpu().numpy(); words.update({int(i): w.copy() for i, w in zip(rows, np.split(d, np.cumsum([len(X[i]) for i in rows])[:-1]))})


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


class Engine:
    """Trains Shifts on all GPUs of the machine, see imitation.py."""

    def __init__(self, run, say, folder, words, end):
        """words: words.npz, see imitation.py."""
        global CKPT; nets, self.end, self.say, self.note = [], end, say, os.path.join(run.dir, "twice.txt")  # note: how many layers had to be computed twice
        if os.path.exists(self.note): CKPT = int(open(self.note).read())
        for d in gpu.devices(): torch.manual_seed(1); nets.append(Shifts(folder, words["common"], words["habit"], words["seen"]).to(d))
        self.trainer, self.gpus = gpu.Trainer(run, say, nets, self.relief), len(nets); say(f"{sum(p.numel() for p in self.trainer.learn[0]) / 1e6:.1f} million trained weights on {self.gpus} GPUs")
        if COMPILE and not CKPT: self.compile()

    def compile(self):
        """Turns the layers into faster code. If that fails, they run as they are."""
        n = TOKENS // 41; X = [np.zeros(k, int) for k in [40] * n + [TOKENS // 2 - 1] * 2 + [383, 40]]
        try: gpu.compile_layers(self.trainer.nets, lambda n: n.lm.model.layers, (range(n), [n, n + 1], [n + 2], [n + 3]), lambda net, g, b: net(*batch(X, b, self.end, self.trainer.devs[g]))[0].sum()); self.say("layers compiled")
        except Exception as e: self.say("layers not compiled:", repr(e)[:300]); self.plain()
        self.trainer.tidy()

    def plain(self):
        torch.compiler.set_stance("default")
        for net in self.trainer.nets:
            for layer in net.lm.model.layers: layer._compiled_call_impl = None

    def plan(self, X, rows, seed, small=False):
        size = STEP // 2 if small else STEP; t = min(TOKENS, size); return plan(X, rows, t, self.gpus * (size // t), seed)

    def relief(self):
        """Has more layers computed twice, which needs less memory and more time."""
        global CKPT
        if CKPT >= len(self.trainer.nets[0].lm.model.layers): return False
        CKPT += 4; self.plain(); open(self.note, "w").write(str(CKPT)); self.say(f"not enough memory, so {CKPT} layers are computed twice"); return True  # plain: see compile_layers in gpu.py

    def rehearse(self, X, y, lr):
        """Trains on the largest batches, so that a lack of memory shows now and not hours later."""
        every = self.plan(X, np.arange(len(X)), 0); m = len(every[0]); big = sorted((b for s in every for b in s), key=lambda b: -len(b) * max(len(X[i]) + 1 for i in b)); self.fit(X, y, [big[a:a + m] for a in range(0, 3 * m, m)], lr)

    def fit(self, X, y, plan, lr, small=False, seed=0, **k):
        def work(net, step, g):
            for rows in plan[step][g::self.gpus]:
                lp, row = net(*batch(X, rows, self.end, self.trainer.devs[g])); yield losses(net, lp, row, torch.as_tensor(y[rows], device=lp.device)).sum() / sum(map(len, plan[step]))
        self.trainer.fit(len(plan), work, lr, **k)

    def predict(self, X, rows, words=None):
        out, todo = np.full((len(X), C), np.nan, np.float32), [b for m in self.plan(X, rows, 0) for b in m]
        self.trainer.everywhere(lambda net, g: [read(net, X, r, self.end, out, words) for r in todo[g::self.gpus]]); return out

    def save(self, path): torch.save(self.trainer.get(), path + ".pt")
    def load(self, path): self.trainer.put(torch.load(path + ".pt"))
    def memory(self): return max((torch.cuda.max_memory_allocated(d) for d in self.trainer.devs if d.type == "cuda"), default=0) / 1e9


def main():
    import imitation
    imitation.main(Engine)

"""The one-read imitator of imitator.py for TPUs, in JAX: same calculation, same scores.

Every passage is read once, alone. The language model scores all possible next words, a small trained part shifts these
scores for each of the 18 authors, and the evidence of all words is added up. All layers of the model are needed, because
it has to predict words. imitation.py says what is trained on which data.
"""
import numpy as np
import jax, jax.numpy as jnp

import groups as G
import imitation
import qwen3_jax as Q
import validate as V
from tpu import COPIES, MESH, PARTS, SAME, Trainer, env, keep, room, stored

RANK, INT8, TOKENS = env("RANK", 16), env("INT8", 1), env("TOKENS", 4096)  # TOKENS: per copy of the model
TOKENS2 = env("TOKENS2", max(512, TOKENS // COPIES))  # the same for stage 2, where the data is small and needs small steps
DEPTHS, PLACES, IMITATE = env("DEPTHS", 8), env("PLACES", 64), env("IMITATE", 1.0)  # layers that the shifting part looks at, evenly spaced; its size; weight of predicting the next word against picking the author
C, SCALE = len(V.LABELS), 2.0
LENGTHS, BLOCKS = (64, 96, 128, 160, 192, 224, 256, 320, 384), 16  # all lengths can be cut into BLOCKS parts: scores for the whole vocabulary are too large to be kept at once


def init(key, cfg, params, habit):
    d, n = cfg["hidden_size"], DEPTHS; k = jax.random.split(key, 5); flat = lambda k, inputs, *s: jax.random.uniform(k, s, jnp.float32, -1, 1) / np.sqrt(inputs)
    return {"lora": Q.init_lora(k[0], params, RANK), "gain": jnp.ones((n, d)), "bias": jnp.zeros((n, d)), "mix1": flat(k[1], n * d, n, d, 512), "mix1b": flat(k[2], n * d, 512),
            "mix2": flat(k[3], 512, 512, PLACES), "mix2b": flat(k[4], 512, PLACES), "turn": jnp.zeros((C, d, PLACES)), "habit": jnp.asarray(habit, jnp.float32) / 10, "heat": jnp.zeros(()), "base": jnp.zeros(C)}


def ready(params, common):
    """Adds the rows of the common words, and their lengths."""
    some = jax.device_put(params["head"][jnp.asarray(common)], SAME); return {**params, "some": some, "size": jax.device_put(jnp.linalg.norm(some.astype(jnp.float32), axis=1), SAME)}


def evidence(cfg, params, net, b, learn=False):
    """Log-probability of every word under every author, rows x words x authors; 0 behind the end of a passage. See Shifts in imitator.py."""
    N, T = b["ids"].shape; full = lambda x, W: jnp.einsum("nsd,vd->nsv", x, W, preferred_element_type=jnp.float32); again = jax.checkpoint if learn else lambda f: f
    taps = Q.hidden(cfg, params, b["ids"], b["mask"], net["lora"], SCALE, bidirectional=False, remat=learn, tap=lambda x: x, taps=DEPTHS)

    def add(total, p):  # one depth at a time: as 32-bit numbers all of them together would fill the memory
        x, gain, bias, w = p; x = x.astype(jnp.float32); m = x.mean(-1, keepdims=True)
        return total + ((x - m) / jnp.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * gain + bias) @ w, None
    g = jax.lax.scan(again(add), jnp.zeros((N, T, 512)), (taps, net["gain"], net["bias"], net["mix1"]))[0]
    g = jax.nn.gelu(g + net["mix1b"], approximate=False) @ net["mix2"] + net["mix2b"]; h = Q.rms(taps[-1], params["norm"], cfg["rms_norm_eps"])
    table, habit, total = jnp.einsum("vd,cdp->cvp", params["some"] / params["size"][:, None], net["turn"]), net["habit"] * 10, jax.nn.logsumexp

    def shift(p):
        h, g, word, slot = p; z, some, d = full(h, params["head"]), full(h, params["some"]), jnp.einsum("nsp,cvp->nscv", g, table) + habit
        whole = total(z, -1); rest = whole + jnp.log1p(-jnp.minimum(jnp.exp(total(some, -1) - whole), 1 - 1e-5))  # rare words are never shifted
        own = jnp.take_along_axis(d, jnp.maximum(slot, 0)[..., None, None], -1)[..., 0] * (slot >= 0)[..., None]
        return jnp.take_along_axis(z, word[..., None], -1) + own - jnp.logaddexp(total(some[:, :, None] + d, -1), rest[..., None])
    cut = lambda a: jnp.moveaxis(a.reshape(N, BLOCKS, T // BLOCKS, *a.shape[2:]), 1, 0)
    return jnp.moveaxis(jax.lax.map(again(shift), tuple(map(cut, (h, g, b["word"], b["slot"])))), 0, 1).reshape(N, T, C) * b["real"][..., None]


def verdict(net, lp):
    """Scores of the passages: the evidence of all words, cooled down because words are not independent, and one constant per author."""
    return lp.sum(1) * 0.3 * jnp.exp(10 * net["heat"]) + 10 * net["base"]


def loss(cfg, params, net, b):
    lp = evidence(cfg, params, net, b, True); pick = jnp.take_along_axis(jax.nn.log_softmax(verdict(net, lp)), b["author"][:, None], 1)[:, 0]
    write = jnp.take_along_axis(lp, b["author"][:, None, None], 2)[..., 0].sum(1) / jnp.maximum(b["real"].sum(1), 1)
    return -((pick + IMITATE * write) * b["weight"]).sum() / b["weight"].sum()


def fixed(n):
    return next(t for t in LENGTHS if t >= n)


def arrays(X, rows, slot, end, tokens=TOKENS):
    """A batch in one of the fixed shapes. Every row is a neutral token and a passage. word: what follows each place; slot: its number among the common words, or -1."""
    T = fixed(1 + max(len(X[i]) for i in rows)); N = room(tokens)(T)
    b = {"ids": np.full((N, T), end, np.int32), "word": np.zeros((N, T), np.int32), "mask": np.zeros((N, T), np.int32), "real": np.zeros((N, T), np.float32)}; b["mask"][:, 0] = 1
    for r, i in enumerate(rows): n = len(X[i]); b["ids"][r, 1:n + 1] = b["word"][r, :n] = X[i]; b["mask"][r, :n + 1] = 1; b["real"][r, :n] = 1
    return {**b, "slot": slot[b["word"]].astype(np.int32)}


class Engine:
    def __init__(self, run, say, folder, words, end):
        common, habit = words["common"], words["habit"]; say(jax.devices()); assert imitation.SMOKE or jax.default_backend() == "tpu", "no TPU in this session"
        cfg, params = Q.load(folder, jnp.bfloat16, None, bool(INT8), Q.placement(MESH), head=True); params = ready(params, common); assert cfg["num_hidden_layers"] % DEPTHS == 0, "the layers cannot be cut into DEPTHS equal parts"
        self.params, self.end, self.slot = params, end, np.full(len(params["head"]), -1); self.slot[common] = np.arange(len(common)); self.net = jax.device_put(init(jax.random.key(1), cfg, params, habit), SAME)
        self.trainer = Trainer(run, say, params, lambda params, net, b, key: loss(cfg, params, net, b)); size = lambda t, f: sum(f(a) for a in jax.tree.leaves(t))
        say(f"{size(self.net, lambda a: a.size) / 1e6:.1f} million trained weights, model GB {size(params, lambda a: a.nbytes) / 1e9:.1f}, {COPIES} copies over {MESH.size} chips")

        @jax.jit
        def answer(params, net, b):
            lp = evidence(cfg, params, net, b); return jax.nn.log_softmax(verdict(net, lp)), (lp - lp.mean(-1, keepdims=True)).astype(jnp.float16)
        self.answer = answer

    def plan(self, X, rows, seed, small=False):
        t = TOKENS2 if small else TOKENS; return [np.concatenate(m[0]) for m in G.steps([[np.array([i]) for i in rows]], lambda s: fixed(1 + len(X[s[0]])), t, 1, np.random.default_rng(seed), room(t))]

    def rehearse(self, X, y, lr): self.fit(X, y, self.plan(X, np.argsort([-len(x) for x in X])[:64], 0), lr)

    def fit(self, X, y, plan, lr, small=False, probe=None, each=None, **k):
        def make(step):
            r = plan[step]; b = arrays(X, r, self.slot, self.end, TOKENS2 if small else TOKENS); n = len(b["ids"]); author, weight = np.zeros(n, np.int32), np.zeros(n, np.float32); author[:len(r)], weight[:len(r)] = y[r], 1
            return {**b, "author": author, "weight": weight}

        def now(f):
            def g(net): self.net = net; return f()
            return g
        self.net = self.trainer.fit(self.net, len(plan), make, lr, probe=probe and now(probe), each=each and (each[0], now(each[1])), **k)

    def predict(self, X, rows, words=None):
        out, wait = np.full((len(X), C), np.nan, np.float32), []

        def take():
            r, (p, w) = wait.pop(0); out[r] = np.asarray(p)[:len(r)]
            if words is not None: w = np.asarray(w); words.update({int(i): w[k, :len(X[i])].copy() for k, i in enumerate(r)})
        for r in self.plan(X, rows, 0):
            wait.append((r, self.answer(self.params, self.net, jax.device_put(arrays(X, r, self.slot, self.end), PARTS))))
            if len(wait) > 20: take()
        while wait: take()
        return out

    def save(self, path): keep(path + ".npz", self.net)
    def load(self, path): self.net = stored(path + ".npz", self.net)
    def memory(self): return max((d.memory_stats() or {}).get("peak_bytes_in_use", 0) for d in jax.local_devices()) / 1e9


def main():
    imitation.main(Engine)

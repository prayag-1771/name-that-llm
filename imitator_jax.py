"""The one-read imitator of imitator.py for TPUs, in JAX: same calculation, same scores.

Every passage is read once, alone. The language model scores all possible next words, a small trained part shifts these
scores for each of the 18 authors, and the evidence of all words is added up. Stage 1 learns from the Open Pool, stage 2
from the competition data, once per fold. All layers of the model are needed, because it has to predict words.
"""
import os, time
import numpy as np
import jax, jax.numpy as jnp
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import groups as G
import qwen3_jax as Q
import resumable
import validate as V
from pacing import Pace, choose_epochs
from tpu import COPIES, MESH, PARTS, SAME, Trainer, env, keep, room, stored

MODEL, RANK, INT8, TOKENS = env("MODEL", "Qwen/Qwen3-14B-Base"), env("RANK", 16), env("INT8", 1), env("TOKENS", 4096)  # TOKENS: per copy of the model
DEPTHS, PLACES = env("DEPTHS", 8), env("PLACES", 64)  # layers that the shifting part looks at, evenly spaced; its size
PASSAGES, HOLD, SEED = env("PASSAGES", 1_500_000), env("HOLD", 2000), env("SEED", 7)  # most passages to read in stage 1; passages set aside for pacing
LR1, LR2, MAX_H, IMITATE = env("LR1", 3e-4), env("LR2", 5e-5), env("MAX_H", 5.5), env("IMITATE", 1.0)  # IMITATE: weight of predicting the next word against picking the author
TOKENS2, ONLY1, SMOKE = env("TOKENS2", max(512, TOKENS // COPIES)), env("ONLY1", 0), env("SMOKE", 0)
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


def draw(pool, n, seed):
    """n passages, balanced over the authors, drawn by the pool's own weights."""
    rng, rows = np.random.default_rng(seed), []
    for c in range(C): i = np.flatnonzero((pool.y == c) & pool.free); rows.append(rng.choice(i, n // C, replace=len(i) < n // C, p=pool.w[i] / pool.w[i].sum()))
    return rng.permutation(np.concatenate(rows))


def main():
    run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n); tag = MODEL.split("/")[-1].lower() + "-imitator"
    say(jax.devices()); assert SMOKE or jax.default_backend() == "tpu", "no TPU in this session"; os.makedirs(path("oof"), exist_ok=True)
    folder = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"], ignore_patterns=["consolidated*"]); say(MODEL, "ready")
    tok = AutoTokenizer.from_pretrained(folder); end, cut = G.Layout(tok).end, lambda texts: G.tokenise(tok, texts, LENGTHS[-1] - 1); _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold, X = V.folds(prompts), cut(text)
    if first := not run.is_done("stage1"):
        pool = G.Pool(hold_rows=600 if SMOKE else HOLD); PX = cut(pool.text); hold = np.flatnonzero(~pool.free); say("pool in word pieces")
        if not os.path.exists(path("words.npz")):
            common, habit = G.habits(np.concatenate(PX), np.r_[0, np.cumsum([len(x) for x in PX])], pool.y, pool.w * pool.free); np.savez(path("words.npz"), common=common, habit=habit)
    z = np.load(path("words.npz")); common = z["common"]; cfg, params = Q.load(folder, jnp.bfloat16, None, bool(INT8), Q.placement(MESH), head=True); params = ready(params, common)
    assert cfg["num_hidden_layers"] % DEPTHS == 0, "the layers cannot be cut into DEPTHS equal parts"; slot = np.full(len(params["head"]), -1); slot[common] = np.arange(len(common))
    net = jax.device_put(init(jax.random.key(1), cfg, params, z["habit"]), SAME); trainer = Trainer(run, say, params, lambda params, net, b, key: loss(cfg, params, net, b))
    say(f"{sum(a.size for a in jax.tree.leaves(net)) / 1e6:.1f} million trained weights, model GB {sum(a.nbytes for a in jax.tree.leaves(params)) / 1e9:.1f}, {COPIES} copies over {MESH.size} chips")

    @jax.jit
    def answer(params, net, b):
        lp = evidence(cfg, params, net, b); return jax.nn.log_softmax(verdict(net, lp)), (lp - lp.mean(-1, keepdims=True)).astype(jnp.float16)

    def steps(X, rows, seed, tokens):
        return [np.concatenate(m[0]) for m in G.steps([[np.array([i]) for i in rows]], lambda s: fixed(1 + len(X[s[0]])), tokens, 1, np.random.default_rng(seed), room(tokens))]

    def predict(net, X, rows, words=None):
        """Log-probabilities of the authors. words: also collect how much better each author explains each word than the average author."""
        out, wait = np.full((len(X), C), np.nan, np.float32), []

        def take():
            r, (p, w) = wait.pop(0); out[r] = np.asarray(p)[:len(r)]
            if words is not None: w = np.asarray(w); words.update({int(i): w[k, :len(X[i])] for k, i in enumerate(r)})
        for r in steps(X, rows, 0, TOKENS):
            wait.append((r, answer(params, net, jax.device_put(arrays(X, r, slot, end), PARTS))))
            if len(wait) > 20: take()
        while wait: take()
        return out

    def feed(X, y, plan, tokens):
        def make(step):
            r = plan[step]; b = arrays(X, r, slot, end, tokens); author, weight = np.zeros(len(b["ids"]), np.int32), np.zeros(len(b["ids"]), np.float32); author[:len(r)], weight[:len(r)] = y[r], 1; return {**b, "author": author, "weight": weight}
        return make

    def results(kind, p, words):
        r = V.report(y, p, prompts, fold); V.save_oof(path("oof"), f"{tag}_{kind}", p, r); say(kind, r)
        np.savez_compressed(path(f"words_{kind}.npz"), words=np.concatenate([words[i] for i in range(len(y))]), start=np.r_[0, np.cumsum([len(x) for x in X])])

    def second_stage(rows, seed, epochs, each=None):
        if run.out_of_time(): run.pause({})
        rows = rows[:200] if SMOKE else rows; plan = [steps(X, np.random.default_rng([seed, e]).permutation(rows), seed * 100 + e, TOKENS2) for e in range(epochs)]
        ends = set(np.cumsum([len(e) for e in plan]).tolist()); plan = [s for e in plan for s in e]
        return trainer.fit(stored(path("stage1.npz"), net), len(plan), feed(X, y, plan, TOKENS2), LR2, each=(ends, each) if each else None, seed=seed)

    everything = np.arange(len(y))
    if first:
        rows = draw(pool, SMOKE or PASSAGES, SEED); plan = steps(PX, rows, 11, TOKENS); say(f"{len(rows)} passages, {len(np.unique(rows))} different ones, {len(plan)} steps")
        net = trainer.fit(net, len(plan), feed(PX, pool.y, plan, TOKENS), LR1, resume=True, pace=Pace(len(plan), max_hours=MAX_H), probe=lambda n: V.bacc(pool.y[hold], predict(n, PX, hold)[hold].argmax(1)))
        keep(path("stage1.npz"), net); words = {}; results("stage1", predict(net, X, everything, words), words); run.mark_done("stage1")
    if ONLY1: run.finish(); return
    if not os.path.exists(path("epochs2.txt")):  # one trial on prompts set aside from fold 0's training rows decides the epochs
        inner = np.isin(prompts, sorted(set(prompts[fold != 0]))[::5]) & (fold != 0); te, sc = np.flatnonzero(inner), []
        second_stage(np.flatnonzero(~inner & (fold != 0)), 99, 2 if SMOKE else 4, lambda n: sc.append(V.bacc(y[te], predict(n, X, te)[te].argmax(1))))
        open(path("epochs2.txt"), "w").write(str(choose_epochs(sc))); say("score after each epoch:", np.round(sc, 4))
    epochs2 = int(open(path("epochs2.txt")).read())
    for k in range(V.N_FOLDS):
        if not run.is_done(f"fold{k}"):
            te, words = np.flatnonzero(fold == k), {}; p = predict(second_stage(np.flatnonzero(fold != k), 1 + k, epochs2), X, te, words)[te]
            np.savez_compressed(path(f"fold{k}.npz"), p=p, words=np.concatenate([words[i] for i in te])); say(f"fold {k}", round(V.bacc(y[te], p.argmax(1)), 4)); run.mark_done(f"fold{k}")
    p, words = np.zeros((len(y), C), np.float32), {}
    for k in range(V.N_FOLDS):
        z, te = np.load(path(f"fold{k}.npz")), np.flatnonzero(fold == k); p[te] = z["p"]; words.update(zip(te.tolist(), np.split(z["words"], np.cumsum([len(X[i]) for i in te])[:-1])))
    results("both", p, words); print("gain from stage 2:", V.compare(y, p, np.load(path(f"oof/{tag}_stage1.npy")), prompts))
    if not run.is_done("final"): keep(path("final.npz"), second_stage(everything, 9, epochs2)); run.mark_done("final")
    run.finish()


if __name__ == "__main__":
    main()

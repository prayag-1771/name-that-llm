"""The reader of reader.py for TPUs, in JAX: same data, same groups, same classifier, same scores."""
import json, os, shutil, time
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

MODEL, KEEP, RANK = env("MODEL", "Qwen/Qwen3-8B-Base"), env("KEEP", 24), env("RANK", 16)
GROUPS, TOKENS = env("GROUPS", 300_000), env("TOKENS", 4096)
LR1, LR2, MAX_H, HOLD = env("LR1", 2e-4), env("LR2", 5e-5), env("MAX_H", 8.0), env("HOLD", 2000)
INT8 = env("INT8", 0)  # 1: frozen weights in 8 bits, so that a 14B model fits on one chip
SEED = env("SEED", 7)  # which pool passages are drawn; the passages set aside stay the same
BYSOURCE = env("BYSOURCE", 0)  # 1: tell the loss how common each model is in the source of a passage
SMOOTH, ONLY1 = env("SMOOTH", 0.05), env("ONLY1", 0)  # label smoothing; 1: stop after stage 1, for short trials
SMOKE = env("SMOKE", 0)
C, TAPS, SCALE = len(V.LABELS), 8, 2.0
LENGTHS = (128, 192, 256, 384, 512, 768, 1024, 1664)
TOKENS2 = env("TOKENS2", max(512, TOKENS // COPIES))  # tokens per copy in stage 2, where the data is small and needs small steps


def init(key, params, width):
    n = 2 * TAPS
    return {"lora": Q.init_lora(key, params, RANK), "gain": jnp.ones((n, width)), "bias": jnp.zeros((n, width)),
            "alone": jnp.zeros((n * width, C)), "out": jnp.zeros(C), "versus": jnp.zeros((n * width, C))}


def scores(cfg, params, net, b, key=None):
    """Class scores for every place of a batch, rows x 4 x 18. b: ids, mask, seg (place of every token, from 1), last, real."""
    N, T = b["ids"].shape; own = (b["seg"][..., None] == jnp.arange(1, 5)).astype(jnp.float32)  # rows x tokens x places
    own, end = own / jnp.maximum(own.sum(1, keepdims=True), 1), jax.nn.one_hot(b["last"], T, axis=1)

    def tap(x):
        return jnp.stack([jnp.einsum("ntw,nts->nsw", x.astype(jnp.float32), w) for w in (own, end)])
    f = Q.hidden(cfg, params, b["ids"], b["mask"], net["lora"], SCALE, remat=key is not None, tap=tap, taps=TAPS)  # taps, mean/end, rows, places, width
    f = f.reshape(2 * TAPS, N, 4, -1); m = f.mean(-1, keepdims=True); f = (f - m) / jnp.sqrt(((f - m) ** 2).mean(-1, keepdims=True) + 1e-5)
    f = f * net["gain"][:, None, None] + net["bias"][:, None, None]
    f = f.transpose(1, 2, 0, 3).reshape(N, 4, -1) * 0.25; real = b["real"][..., None]
    c = f - (f * real).sum(1, keepdims=True) / jnp.maximum(real.sum(1, keepdims=True), 1)
    if key is not None:
        k1, k2 = jax.random.split(key); drop = lambda k, x: x * jax.random.bernoulli(k, 0.9, x.shape) / 0.9
        f, c = drop(k1, f), drop(k2, c)
    return f @ net["alone"] + net["out"] + c @ net["versus"]


def losses(s, y, share, smooth=SMOOTH):
    """The loss of reader.py: cross-entropy per passage, with the log share of every model in the passage's source."""
    lp = jax.nn.log_softmax(s + share)
    return -(1 - smooth) * jnp.take_along_axis(lp, y[..., None], -1)[..., 0] - smooth * (jax.nn.softmax(share) * lp).sum(-1)


def fetch(name, layers):
    """Downloads a model from Hugging Face to the disk with the most room, but only the files with its first layers."""
    home = max((p for p in (os.path.expanduser("~"), "/tmp", "/dev/shm") if os.path.isdir(p)), key=lambda p: shutil.disk_usage(p).free); get = lambda files, **k: snapshot_download(name, allow_patterns=files, cache_dir=os.path.join(home, "models"), **k)
    folder = get(["*.json", "*.txt"]); index = os.path.join(folder, "model.safetensors.index.json")
    if not os.path.exists(index): return get(["*.json", "*.safetensors", "*.txt"], ignore_patterns=["consolidated*"])
    number = lambda k: int(k.split("layers.")[1].split(".")[0]) if "layers." in k else -1; skip = ("lm_head", "vision", "visual", "projector", "adapter")
    return get(["*.json", "*.txt", *{f for k, f in json.load(open(index))["weight_map"].items() if number(k) < layers and not any(s in k for s in skip)}])


def tokenizer(folder):
    try: return AutoTokenizer.from_pretrained(folder)
    except Exception as x:  # an older library does not know the newest kinds of tokenizers, but it can read their file
        from transformers import PreTrainedTokenizerFast
        print("the tokenizer is read directly from its file:", str(x)[:150], flush=True); c = json.load(open(os.path.join(folder, "tokenizer_config.json")))
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"), eos_token=c["eos_token"])


def fixed(n):
    return next(t for t in LENGTHS if t >= n)


def arrays(lay, X, batch, tokens=TOKENS):
    """A batch in one of the fixed shapes: one row per group with four places for answers. Empty places are marked as not real.
    Also returns the passages and where each one sits: its row and its place."""
    ids, mask, seg, last, grp, rows = lay.arrays(X, batch); b, t = ids.shape; T = fixed(t); N = room(tokens)(T)
    place = np.concatenate([np.arange(len(s)) for s in batch])
    out = {"ids": np.full((N, T), lay.end, np.int32), "mask": np.zeros((N, T), np.int32), "seg": np.zeros((N, T), np.int32),
           "last": np.zeros((N, 4), np.int32), "real": np.zeros((N, 4), np.float32)}
    out["mask"][:, 0] = 1  # an empty row still needs one visible token
    out["ids"][:b, :t], out["mask"][:b, :t], out["seg"][:b, :t] = ids, mask, np.r_[0, place + 1][seg]
    out["last"][grp, place], out["real"][grp, place] = last - grp * t, 1
    return out, rows, (grp, place)


def main():
    run, t0 = resumable.Run(), time.time()
    say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    os.makedirs(os.path.join(run.dir, "oof"), exist_ok=True); path = lambda n: os.path.join(run.dir, n)
    tag = MODEL.split("/")[-1].lower() + "-jax"; say(jax.devices()); assert SMOKE or jax.default_backend() == "tpu", "no TPU in this session"
    folder = MODEL if os.path.isdir(MODEL) else fetch(MODEL, KEEP); say(MODEL, "ready")
    tok = tokenizer(folder); lay = G.Layout(tok)
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
    fold, X = V.folds(prompts), G.tokenise(tok, text)
    cfg, params = Q.load(folder, jnp.bfloat16, KEEP, bool(INT8), Q.placement(MESH)); net = jax.device_put(init(jax.random.key(1), params, cfg["hidden_size"]), SAME)
    say(f"{sum(a.size for a in jax.tree.leaves(net)) / 1e6:.1f} million trained weights, model GB {sum(a.nbytes for a in jax.tree.leaves(params)) / 1e9:.1f}, {COPIES} copies over {MESH.size} chips")

    @jax.jit
    def answer(params, net, b):
        return jax.nn.log_softmax(scores(cfg, params, net, b))

    def loss(params, net, batch, key):
        b, target, weight, share = batch
        return (losses(scores(cfg, params, net, b, key), target, share) * weight).sum() / weight.sum()
    trainer = Trainer(run, say, params, loss)
    size = lambda X: (lambda f: lambda s: fixed(f(s)))(lay.length(X))

    def predict(net, X, plan):
        out, wait = np.full((len(X), C), np.nan, np.float32), []
        for m in G.steps([plan], size(X), TOKENS, 1, np.random.default_rng(0), room(TOKENS)):
            b, rows, at = arrays(lay, X, m[0]); wait.append((rows, at, answer(params, net, jax.device_put(b, PARTS))))
            if len(wait) > 20:
                r, a, p = wait.pop(0); out[r] = np.asarray(p)[a]
        for r, a, p in wait: out[r] = np.asarray(p)[a]
        return out

    def feed(X, y, plan, cw=None, share=None, tokens=TOKENS):
        """The arrays of every step: the batch, who wrote each answer, its weight in the loss, and what its source gives away."""
        cw = np.ones(C, np.float32) if cw is None else cw; table, source = share or (np.zeros((1, C), np.float32), np.zeros(len(y), int))

        def make(step):
            b, rows, at = arrays(lay, X, plan[step][0], tokens); P = b["real"].shape; target, weight, off = np.zeros(P, np.int32), np.zeros(P, np.float32), np.zeros((*P, C), np.float32)
            target[at], weight[at], off[at] = y[rows], cw[y[rows]], table[source[rows]]; return b, target, weight, off
        return make

    def test_rows(net, rows, seed=5):
        return {k: predict(net, X, G.split_all(rows, y, prompts, seed, k))[rows] for k in (1, 2, 4)}

    def results(kind, outs):
        outs = {**{f"k{k}": v for k, v in outs.items()}, "mix": np.mean([outs[k] for k in (1, 2, 4)], 0)}
        for k, v in outs.items():
            r = V.report(y, v, prompts, fold); V.save_oof(path("oof"), f"{tag}_{kind}_{k}", v, r); say(kind, k, r)
        print("pairs against alone:", V.compare(y, outs["k2"], outs["k1"], prompts), flush=True)
        return outs

    def second_stage(rows, seed, epochs, each=None):
        if run.out_of_time():
            run.pause({})
        rows = rows[:200] if SMOKE else rows; eps = [G.split_all(rows, y, prompts, seed * 100 + e) for e in range(epochs)]
        plan = [G.steps([e], size(X), TOKENS2, 1, np.random.default_rng(seed), room(TOKENS2)) for e in eps]
        ends = set(np.cumsum([len(e) for e in plan]).tolist()); plan = [s for e in plan for s in e]
        return trainer.fit(stored(path("stage1.npz"), net), len(plan), feed(X, y, plan, tokens=TOKENS2), LR2, each=(ends, each) if each else None, seed=seed)

    everything = np.arange(len(y))
    if not run.is_done("stage1"):
        pool = G.Pool(hold_rows=600 if SMOKE else HOLD); plan = pool.plan(SMOKE or GROUPS, SEED); cw = G.class_weights(plan, pool.y); PX = [None] * len(pool.y)
        use = np.unique(np.concatenate(plan + pool.hold)); hold = np.concatenate(pool.hold)
        for i, x in zip(use, G.tokenise(tok, pool.text[use])): PX[i] = x
        st = G.steps([plan], size(PX), TOKENS, 1, np.random.default_rng(11), room(TOKENS)); say(f"{len(plan)} groups, {sum(map(len, plan))} passages, {len(st)} steps")
        pace = Pace(len(st), max_hours=MAX_H)
        net = trainer.fit(net, len(st), feed(PX, pool.y, st, cw, (pool.shares(plan, cw), pool.source) if BYSOURCE else None), LR1, resume=True, pace=pace,
                          probe=lambda n: V.bacc(pool.y[hold], predict(n, PX, pool.hold)[hold].argmax(1)))
        keep(path("stage1.npz"), net); results("stage1", test_rows(net, everything)); run.mark_done("stage1")
    if ONLY1:
        run.finish(); return
    if not os.path.exists(path("epochs2.txt")):  # one trial on prompts set aside from fold 0's training rows decides the epochs
        inner = np.isin(prompts, sorted(set(prompts[fold != 0]))[::5]) & (fold != 0); te, sc = np.flatnonzero(inner), []
        second_stage(np.flatnonzero(~inner & (fold != 0)), 99, 2 if SMOKE else 4,
                     lambda n: sc.append(V.bacc(y[te], predict(n, X, G.split_all(te, y, prompts, 5, 2))[te].argmax(1))))
        open(path("epochs2.txt"), "w").write(str(choose_epochs(sc))); say("score after each epoch:", np.round(sc, 4))
    epochs2 = int(open(path("epochs2.txt")).read())
    for k in range(V.N_FOLDS):
        if not run.is_done(f"fold{k}"):
            te = np.flatnonzero(fold == k); o = test_rows(second_stage(np.flatnonzero(fold != k), 1 + k, epochs2), te)
            np.savez(path(f"fold{k}.npz"), **{f"k{s}": v for s, v in o.items()}); say(f"fold {k}", {s: round(V.bacc(y[te], v.argmax(1)), 4) for s, v in o.items()}); run.mark_done(f"fold{k}")
    outs = {s: np.zeros((len(y), C), np.float32) for s in (1, 2, 4)}
    for k in range(V.N_FOLDS):
        z = np.load(path(f"fold{k}.npz"))
        for s in outs: outs[s][fold == k] = z[f"k{s}"]
    outs = results("both", outs); print("gain from stage 2:", V.compare(y, outs["mix"], np.load(path(f"oof/{tag}_stage1_mix.npy")), prompts))
    if not run.is_done("final"):
        keep(path("final.npz"), second_stage(everything, 9, epochs2)); run.mark_done("final")
    run.finish()

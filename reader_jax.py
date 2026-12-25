"""The reader of reader.py for one TPU chip, in JAX: same data, same groups, same classifier, same scores.

A TPU wants fixed shapes, so sequences are padded to a few lengths and every batch of one length has the same size.
"""
import os, time
import numpy as np
import jax, jax.numpy as jnp
import optax
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import groups as G
import qwen3_jax as Q
import resumable
import validate as V
from pacing import Pace, choose_epochs

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, KEEP, RANK = env("MODEL", "Qwen/Qwen3-8B-Base"), env("KEEP", 24), env("RANK", 16)
GROUPS, TOKENS = env("GROUPS", 300_000), env("TOKENS", 4096)
LR1, LR2, MAX_H, PROBES, HOLD = env("LR1", 2e-4), env("LR2", 5e-5), env("MAX_H", 8.0), env("PROBES", 12), env("HOLD", 2000)
INT8 = env("INT8", 0)  # 1: frozen weights in 8 bits, so that a 14B model fits on one chip
SEED = env("SEED", 7)  # which pool passages are drawn; the passages set aside stay the same
BYSOURCE = env("BYSOURCE", 0)  # 1: tell the loss how common each model is in the source of a passage
SMOKE = env("SMOKE", 0)
C, TAPS, SCALE = len(V.LABELS), 8, 2.0
LENGTHS = (128, 192, 256, 384, 512, 768, 1024, 1664)


def init(key, params, width):
    n = 2 * TAPS
    return {"lora": Q.init_lora(key, params, RANK), "gain": jnp.ones((n, width)), "bias": jnp.zeros((n, width)),
            "alone": jnp.zeros((n * width, C)), "out": jnp.zeros(C), "versus": jnp.zeros((n * width, C))}


def scores(cfg, params, net, b, key=None):
    """Class scores for every passage slot of a batch. b: ids, mask, seg, last, grp, real."""
    P, B = len(b["last"]), len(b["ids"]); seg = b["seg"].reshape(-1)
    count = jnp.maximum(jax.ops.segment_sum(jnp.ones_like(seg, jnp.float32), seg, P + 1)[1:], 1)[:, None]

    def tap(x):
        h = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
        return jnp.stack([jax.ops.segment_sum(h, seg, P + 1)[1:] / count, h[b["last"]]])
    f = Q.hidden(cfg, params, b["ids"], b["mask"], net["lora"], SCALE, remat=key is not None, tap=tap, taps=TAPS)  # taps, mean/end, passage, width
    f = f.reshape(2 * TAPS, P, -1); m = f.mean(-1, keepdims=True); f = (f - m) / jnp.sqrt(((f - m) ** 2).mean(-1, keepdims=True) + 1e-5)
    f = f * net["gain"][:, None] + net["bias"][:, None]
    f = f.transpose(1, 0, 2).reshape(P, -1) * 0.25; real = b["real"][:, None]
    centre = jax.ops.segment_sum(f * real, b["grp"], B) / jnp.maximum(jax.ops.segment_sum(real, b["grp"], B), 1); c = f - centre[b["grp"]]
    if key is not None:
        k1, k2 = jax.random.split(key); drop = lambda k, x: x * jax.random.bernoulli(k, 0.9, x.shape) / 0.9
        f, c = drop(k1, f), drop(k2, c)
    return f @ net["alone"] + net["out"] + c @ net["versus"]


def losses(s, y, share, smooth=0.05):
    """The loss of reader.py: cross-entropy per passage, with the log share of every model in the passage's source."""
    lp = jax.nn.log_softmax(s + share)
    return -(1 - smooth) * jnp.take_along_axis(lp, y[:, None], 1)[:, 0] - smooth * (jax.nn.softmax(share) * lp).sum(-1)


def fixed(n):
    return next(t for t in LENGTHS if t >= n)


def arrays(lay, X, batch):
    """A batch in one of the fixed shapes; empty rows and passage slots are marked as not real."""
    ids, mask, seg, last, grp, rows = lay.arrays(X, batch); T = fixed(ids.shape[1]); B = max(1, TOKENS // T); P, n = 4 * B, len(rows)
    out = {"ids": np.full((B, T), lay.end, np.int32), "mask": np.zeros((B, T), np.int32), "seg": np.zeros((B, T), np.int32),
           "last": np.zeros(P, np.int32), "grp": np.zeros(P, np.int32), "real": np.zeros(P, np.float32)}
    b, t = ids.shape; out["mask"][:, 0] = 1  # an empty row still needs one visible token
    out["ids"][:b, :t], out["mask"][:b, :t], out["seg"][:b, :t] = ids, mask, seg
    out["last"][:n], out["grp"][:n], out["real"][:n] = last // t * T + last % t, grp, 1
    return out, rows


def main():
    run, t0 = resumable.Run(), time.time()
    say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    os.makedirs(os.path.join(run.dir, "oof"), exist_ok=True); path = lambda n: os.path.join(run.dir, n)
    tag = MODEL.split("/")[-1].lower() + "-jax"; say(jax.devices()); assert SMOKE or jax.default_backend() == "tpu", "no TPU in this session"
    folder = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]); say(MODEL, "downloaded")
    tok = AutoTokenizer.from_pretrained(folder); lay = G.Layout(tok)
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
    fold, X = V.folds(prompts), G.tokenise(tok, text)
    cfg, params = Q.load(folder, jnp.bfloat16, KEEP, bool(INT8)); net = init(jax.random.key(1), params, cfg["hidden_size"])
    say(f"{sum(a.size for a in jax.tree.leaves(net)) / 1e6:.1f} million trained weights, model GB {sum(a.nbytes for a in jax.tree.leaves(params)) / 1e9:.1f}")
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam(), optax.add_decayed_weights(0.01))

    @jax.jit
    def answer(params, net, b):
        return jax.nn.log_softmax(scores(cfg, params, net, b))

    def train(params, net, opt, b, target, weight, share, lr, key):
        def loss(net):
            return (losses(scores(cfg, params, net, b, key), target, share) * weight).sum() / weight.sum()
        l, g = jax.value_and_grad(loss)(net); up, opt = tx.update(g, opt, net)
        return jax.tree.map(lambda p, u: p - lr * u, net, up), opt, l
    train = jax.jit(train, donate_argnums=(1, 2))
    size = lambda X: (lambda f: lambda s: fixed(f(s)))(lay.length(X))

    def predict(net, X, plan):
        out, wait = np.full((len(X), C), np.nan, np.float32), []
        for m in G.steps([plan], size(X), TOKENS, 1, np.random.default_rng(0)):
            b, rows = arrays(lay, X, m[0]); wait.append((rows, answer(params, net, b)))
            if len(wait) > 20:
                r, p = wait.pop(0); out[r] = np.asarray(p)[:len(r)]
        for r, p in wait: out[r] = np.asarray(p)[:len(r)]
        return out

    def fit(net, X, y, plan, lr, cw=None, resume=False, pace=None, probe=None, each=None, seed=0, share=None):
        opt = tx.init(net); total, warm, step, used, avg = len(plan), max(1, len(plan) // 10), 0, 0.0, None
        shape = pace.lr if pace else lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        cw = np.ones(C, np.float32) if cw is None else cw; key = jax.random.key(seed); table, source = share or (np.zeros((1, C), np.float32), np.zeros(len(y), int))
        if resume and (ck := run.load()):
            net, opt = jax.tree.map(jnp.asarray, ck["net"]), jax.tree.unflatten(jax.tree.structure(opt), [jnp.asarray(a) for a in ck["opt"]])
            step, used = ck["step"], ck["used"]; pace.load(ck["pace"]); say("resumed at step", step)
        t, first = time.time(), step
        while step < total and not (pace and pace.done(step)):
            b, rows = arrays(lay, X, plan[step][0]); P = len(b["real"]); target, weight, off = np.zeros(P, np.int32), np.zeros(P, np.float32), np.zeros((P, C), np.float32)
            target[:len(rows)], weight[:len(rows)], off[:len(rows)] = y[rows], cw[y[rows]], table[source[rows]]
            net, opt, l = train(params, net, opt, b, target, weight, off, np.float32(lr * shape(step)), jax.random.fold_in(key, step)); step += 1
            if step % 20 == 0:  # reading the loss also keeps the queue of pending steps short
                v = float(l); avg = v if avg is None else 0.9 * avg + 0.1 * v
                if not np.isfinite(v): raise RuntimeError("loss is not a number")
                h = (time.time() - t) / 3600
                if pace: pace.clock(step, used + h, h / (step - first))
                if resume and step % 200 == 0:
                    s = h * 3600 / (step - first); say(f"step {step}/{total} loss {avg:.3f}, {s:.2f} s/step, at most {(min(total, pace.end) - step) * s / 60:.0f} min left")
            if probe and step % max(1, total // PROBES) == 0 and step < pace.tail:
                v = probe(net); pace.probe(step, v); say(f"held-out score at step {step}: {v:.4f}", f"-> winding down, {pace.why}" if pace.tail == step else "")
            if each and step in each[0]: each[1](net)
            if resume and (run.should_save() or run.out_of_time()):
                st = {"net": jax.device_get(net), "opt": jax.device_get(jax.tree.leaves(opt)), "step": step, "used": used + (time.time() - t) / 3600, "pace": pace.state()}
                run.pause(st) if run.out_of_time() else run.save(st)
        return net

    def test_rows(net, rows, seed=5):
        return {k: predict(net, X, G.split_all(rows, y, prompts, seed, k))[rows] for k in (1, 2, 4)}

    def results(kind, outs):
        outs = {**{f"k{k}": v for k, v in outs.items()}, "mix": np.mean([outs[k] for k in (1, 2, 4)], 0)}
        for k, v in outs.items():
            r = V.report(y, v, prompts, fold); V.save_oof(path("oof"), f"{tag}_{kind}_{k}", v, r); say(kind, k, r)
        print("pairs against alone:", V.compare(y, outs["k2"], outs["k1"], prompts), flush=True)
        return outs

    def keep(net, name):
        flat, _ = jax.tree_util.tree_flatten_with_path(jax.device_get(net))
        np.savez(path(name), **{jax.tree_util.keystr(k): v for k, v in flat})

    def stored(name):
        z = np.load(path(name)); flat, tree = jax.tree_util.tree_flatten_with_path(net)
        return jax.tree.unflatten(tree, [jnp.asarray(z[jax.tree_util.keystr(k)]) for k, _ in flat])

    def second_stage(rows, seed, epochs, each=None):
        if run.out_of_time():
            run.pause({})
        rows = rows[:200] if SMOKE else rows; eps = [G.split_all(rows, y, prompts, seed * 100 + e) for e in range(epochs)]
        plan = [G.steps([e], size(X), TOKENS, 1, np.random.default_rng(seed)) for e in eps]
        return fit(stored("stage1.npz"), X, y, [s for e in plan for s in e], LR2, each=(set(np.cumsum([len(e) for e in plan]).tolist()), each) if each else None, seed=seed)

    everything = np.arange(len(y))
    if not run.is_done("stage1"):
        pool = G.Pool(hold_rows=600 if SMOKE else HOLD); plan = pool.plan(SMOKE or GROUPS, SEED); cw = G.class_weights(plan, pool.y); PX = [None] * len(pool.y)
        use = np.unique(np.concatenate(plan + pool.hold)); hold = np.concatenate(pool.hold)
        for i, x in zip(use, G.tokenise(tok, pool.text[use])): PX[i] = x
        st = G.steps([plan], size(PX), TOKENS, 1, np.random.default_rng(11)); say(f"{len(plan)} groups, {sum(map(len, plan))} passages, {len(st)} steps")
        pace = Pace(len(st), max_hours=MAX_H)
        net = fit(net, PX, pool.y, st, LR1, cw, resume=True, pace=pace, probe=lambda n: V.bacc(pool.y[hold], predict(n, PX, pool.hold)[hold].argmax(1)),
                  share=(pool.shares(plan, cw), pool.source) if BYSOURCE else None)
        keep(net, "stage1.npz"); results("stage1", test_rows(net, everything)); run.mark_done("stage1")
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
        keep(second_stage(everything, 9, epochs2), "final.npz"); run.mark_done("final")
    run.finish()

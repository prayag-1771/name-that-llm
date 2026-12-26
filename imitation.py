"""How an imitator is trained: stage 1 on the Open Pool, stage 2 on the competition data, once per fold.

GPUs and TPUs differ only in how they calculate. That part is an Engine, see imitator.py for GPUs and imitator_jax.py for TPUs.
"""
import os, shutil, tempfile, time
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import groups as G
import resumable
import validate as V
from pacing import Pace, choose_epochs

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, PASSAGES, HOLD, SEED = env("MODEL", "Qwen/Qwen3-4B-Base"), env("PASSAGES", 1_500_000), env("HOLD", 2000), env("SEED", 7)  # most passages to read in stage 1; passages set aside for pacing
LR1, LR2, MAX_H = env("LR1", 2e-4), env("LR2", 5e-5), env("MAX_H", 5.5)
ONLY1, SMOKE = env("ONLY1", 0), env("SMOKE", 0)  # 1: stop after stage 1; a few passages only, to test the whole path
START, EPOCHS2 = env("START", ""), env("EPOCHS2", 0)  # stage-1 weights of an earlier run to go on from; epochs of stage 2 (0: one trial decides)
INSIDE = env("INSIDE", 0)  # 1: only models of the same company are rivals, so companies with a single model are left out of stage 1
C = len(V.LABELS)


def draw(pool, n, seed):
    """n passages, balanced over the authors, drawn by the pool's own weights."""
    rng, rows, authors = np.random.default_rng(seed), [], [c for c in range(C) if not INSIDE or (V.FAMILY == V.FAMILY[c]).sum() > 1]; m = n // len(authors)
    for c in authors: i = np.flatnonzero((pool.y == c) & pool.free); rows.append(rng.choice(i, m, replace=len(i) < m, p=pool.w[i] / pool.w[i].sum()))
    return rng.permutation(np.concatenate(rows))


def main(Engine):
    """An Engine has: plan(X, rows, seed, small), the batches of all steps; rehearse(X, y, lr), a short training on the largest batches; fit(X, y, plan, lr, small, ...); predict(X, rows, words), log-probabilities of the authors,
    and in words how much better each author explains each word than the average author; save(path), load(path) and memory()."""
    run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n); os.makedirs(path("oof"), exist_ok=True)
    folder = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"], ignore_patterns=["consolidated*"]); say(MODEL, "ready"); tag = MODEL.split("/")[-1].lower() + "-imitator"
    tok = AutoTokenizer.from_pretrained(folder); cut = lambda texts: G.tokenise(tok, texts, G.LONGEST); _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold, X, everything = V.folds(prompts), cut(text), np.arange(len(y))
    if first := not run.is_done("stage1"):
        pool = G.Pool(hold_rows=600 if SMOKE else HOLD); PX = cut(pool.text); hold = np.flatnonzero(~pool.free); say("pool in word pieces")
        if START and not os.path.exists(path("words.npz")): shutil.copy(os.path.join(os.path.dirname(G.find(START)), "words.npz"), path("words.npz"))  # the weights belong to these words
        if not os.path.exists(path("words.npz")):
            ids = np.concatenate(PX); common, habit = G.habits(ids, np.r_[0, np.cumsum([len(x) for x in PX])], pool.y, pool.w * pool.free); np.savez(path("words.npz"), common=common, habit=habit, seen=np.unique(ids))
    e = Engine(run, say, folder, np.load(path("words.npz")), G.Layout(tok).end)

    def results(kind, p, words):
        r = V.report(y, p, prompts, fold); V.save_oof(path("oof"), f"{tag}_{kind}", p, r); say(kind, r)
        np.savez_compressed(path(f"words_{kind}.npz"), words=np.concatenate([words[i] for i in everything]), start=np.r_[0, np.cumsum([len(x) for x in X])])

    def second_stage(rows, seed, epochs, each=None):
        if run.out_of_time(): run.pause({})
        e.load(path("stage1")); rows = rows[:200] if SMOKE else rows; plan = [e.plan(X, np.random.default_rng([seed, k]).permutation(rows), seed * 100 + k, True) for k in range(epochs)]
        e.fit(X, y, [s for p in plan for s in p], LR2, True, each=(set(np.cumsum([len(p) for p in plan]).tolist()), each) if each else None, seed=seed)

    if first:
        if not run.state.get("ckpt"):  # the largest batches first: if the memory is too small, that should show now
            start = os.path.join(tempfile.mkdtemp(), "start"); e.save(start); t = time.time(); e.rehearse(X, y, LR1); e.predict(X, everything[:64]); say(f"the largest batches took {time.time() - t:.0f} s, peak memory GB {e.memory():.1f}"); e.load(start)
            if START: e.load(os.path.splitext(G.find(START))[0]); say("going on from", G.find(START))
        rows = draw(pool, SMOKE or PASSAGES, SEED); plan = e.plan(PX, rows, 11); say(f"{len(rows)} passages, {len(np.unique(rows))} different ones, {len(plan)} steps")
        e.fit(PX, pool.y, plan, LR1, resume=True, pace=Pace(len(plan), max_hours=MAX_H), probe=lambda: V.bacc(pool.y[hold], e.predict(PX, hold)[hold].argmax(1)))
        e.save(path("stage1")); words = {}; results("stage1", e.predict(X, everything, words), words); run.mark_done("stage1")
    if ONLY1: run.finish(); return
    if not EPOCHS2 and not os.path.exists(path("epochs2.txt")):  # one trial on prompts set aside from fold 0's training rows decides the epochs
        inner = np.isin(prompts, sorted(set(prompts[fold != 0]))[::5]) & (fold != 0); te, sc = np.flatnonzero(inner), []
        second_stage(np.flatnonzero(~inner & (fold != 0)), 99, 2 if SMOKE else 4, lambda: sc.append(V.bacc(y[te], e.predict(X, te)[te].argmax(1))))
        open(path("epochs2.txt"), "w").write(str(choose_epochs(sc))); say("score after each epoch:", np.round(sc, 4))
    epochs2 = EPOCHS2 or int(open(path("epochs2.txt")).read())
    for k in range(V.N_FOLDS):
        if not run.is_done(f"fold{k}"):
            te, words = np.flatnonzero(fold == k), {}; second_stage(np.flatnonzero(fold != k), 1 + k, epochs2); p = e.predict(X, te, words)[te]
            np.savez_compressed(path(f"fold{k}.npz"), p=p, words=np.concatenate([words[i] for i in te])); say(f"fold {k}", round(V.bacc(y[te], p.argmax(1)), 4)); run.mark_done(f"fold{k}")
    p, words = np.zeros((len(y), C), np.float32), {}
    for k in range(V.N_FOLDS):
        z, te = np.load(path(f"fold{k}.npz")), np.flatnonzero(fold == k); p[te] = z["p"]; words.update(zip(te.tolist(), np.split(z["words"], np.cumsum([len(X[i]) for i in te])[:-1])))
    results("both", p, words); print("gain from stage 2:", V.compare(y, p, np.load(path(f"oof/{tag}_stage1.npy")), prompts))
    if not run.is_done("final"): second_stage(everything, 9, epochs2); e.save(path("final")); run.mark_done("final")
    run.finish()

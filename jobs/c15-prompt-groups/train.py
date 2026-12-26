"""Which answers share a prompt? Ways to decide, compared on pretend tests with known prompts. Runs on a free CPU.

The embeddings come from jobs/c14-prompt-embeddings. A pretend test has about 4,000 passages, like the real one: one to four
answers to each of 1,200 prompts of the public pool, to every training prompt and to 250 newer prompts, all mixed. The pair
model learns from the other 1,200 pool prompts. The training and the newer prompts are never used to learn or to choose.
"""
import json, os, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer

import grouping as R
import groups as G
import pairs as P
import resumable

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n); DRAWS = int(os.environ.get("NTL_DRAWS", 2))
d = pd.read_parquet(G.find("texts.parquet")); E = {n: np.load(G.find(n + ".npy")).astype(np.float32) for n in ("plain", "adapter")}; key, source, text = pd.factorize(d["key"])[0], d["source"].to_numpy(str), d["text"].to_numpy(object); shape = P.form(text)
half = np.random.default_rng(0).permutation(np.arange(key.max() + 1) % 2)[key]; say({s: int((source == s).sum()) for s in np.unique(source)})


def draw(h, seed):
    """Rows of a pretend test: the pool prompts of one half, all newer prompts, and one to four answers to every training prompt."""
    rng = np.random.default_rng(seed); rows = [np.flatnonzero((source == "newer") | (source == "pool") & (half == h))] + [rng.permutation(np.flatnonzero(key == k))[:rng.integers(1, 5)] for k in np.unique(key[source == "training"])]; rows = np.concatenate(rows)
    return rng.permutation(rows)[:4000]


def shared_words(texts):
    """The likeness of the public notebooks before they had embeddings. They join passages above 0.15."""
    x = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(texts); return (x @ x.T).toarray().astype(np.float32)


tests = {}
for h in (0, 1):
    for s in range(DRAWS):
        r = draw(h, 10 * s + h); S = P.views(text[r].tolist(), {n: e[r] for n, e in E.items()}); pairs = P.likely(S); X = np.concatenate([P.describe(S, pairs), P.differ(shape[r], pairs)], 1); y = key[r][pairs[:, 0]] == key[r][pairs[:, 1]]; same = key[r][:, None] == key[r][None]
        tests[h, s] = dict(rows=r, pairs=pairs, X=X, y=y, fit=(source[r][pairs] == "pool").all(1), S={n: S[n] for n in S if n.split()[0] in E} | {"public words": shared_words(text[r])}, names=list(S)); say("pretend test", h, s, ":", len(r), "passages,", len(np.unique(key[r])), "prompts,", len(pairs), "likely pairs,", int(y.sum()), "right ones; missed by the shortlist:", int(np.triu(same, 1).sum() - y.sum()))
names = tests[0, 0]["names"]; columns = lambda *views: np.concatenate([np.arange(P.PER_VIEW) + P.PER_VIEW * names.index(v) for v in views]); words, rest = columns("word", "phrase", "letter", "topic"), np.arange(P.PER_VIEW * len(names), tests[0, 0]["X"].shape[1]); emb = {n: columns(n, n + " centred") for n in E}
WAYS = {"words only": words, "words, plain": np.r_[words, emb["plain"]], "words, adapter": np.r_[words, emb["adapter"]], "words, plain, adapter": np.r_[words, emb["plain"], emb["adapter"]], "words, adapter, form": np.r_[words, emb["adapter"], rest], "everything": np.arange(tests[0, 0]["X"].shape[1]), "adapter only": emb["adapter"]}
rows = []


def judge(way, cut, cap, h, s, guess):
    t = tests[h, s]; truth, where = key[t["rows"]], source[t["rows"]]; line = dict(way=way, cut=cut, cap=cap, half=h, draw=s, points=P.points(guess, truth), possible=P.points(truth, truth))
    for n in np.unique(where): i = np.flatnonzero(where == n); g, k = guess[i][:, None] == guess[None], truth[i][:, None] == truth[None]; line |= {n + " points": P.points(guess, truth, i), n + " found": ((g & k).sum() - len(i)) / max(1, k.sum() - len(i)), n + " right": ((g & k).sum() - len(i)) / max(1, g.sum() - len(i)), n + " exact": (g == k).all(1).mean()}
    rows.append(line)


def judge_all(todo):
    """todo: (way, similarity, cut-offs, largest group, half, draw). All cut-offs of one way come from one pass."""
    for (way, S, cuts, cap, h, s), past in zip(todo, Parallel(4)(delayed(P.joins)(S, min(cuts), cap) for _, S, cuts, cap, _, _ in todo)):
        for cut in cuts: judge(way, round(float(cut), 2), cap, h, s, P.cut(past, len(S), cut))


# one cut-off on one similarity, as in the public notebooks
grid = lambda n: np.arange(.05, .55, .05) if n == "public words" else np.arange(.2, .8, .05) if "centred" in n else np.arange(.4, .9, .05); judge_all([(n, S, grid(n), 18, h, s) for (h, s), t in tests.items() for n, S in t["S"].items()]); S = tests[0, 0]["S"]["plain"][:900, :900]; assert (P.cut(P.joins(S, .5), 900, .6) == R.link(S, .6, 18)).all(); say("similarity cut-offs tried"); proba = {}
for h in (0, 1):  # learn on one half of the pool prompts, judge on the other
    learnt = [t for (k, _), t in tests.items() if k != h]; X, y = np.concatenate([t["X"][t["fit"]] for t in learnt]), np.concatenate([t["y"][t["fit"]] for t in learnt])
    todo = []
    for way, c in WAYS.items():
        m = P.learn(X[:, c], y)
        for s in range(DRAWS):
            t = tests[h, s]; p = m.predict_proba(t["X"][:, c])[:, 1]; proba[way, h, s] = p; T = P.table(p, t["pairs"], len(t["rows"]))
            todo += [("pairs: " + way, T, (.2, .3, .4, .5, .6, .7), cap, h, s) for cap in ((18, 6, 4) if way in ("words, adapter", "everything") else (18,))]
    judge_all(todo)
    say("learnt from half", 1 - h, "with", len(y), "pairs")
r = pd.DataFrame(rows); r.to_csv(path("ways.csv"), index=False); r["way"] = r["way"].str.ljust(30); m = r.drop(columns=["half", "draw"]).groupby(["way", "cap", "cut"]).mean(); best = m.loc[m.groupby(["way", "cap"])["points"].idxmax()].sort_values("points", ascending=False)
pd.set_option("display.width", 250, "display.max_columns", 30); print("\npoints: what the groups are worth to a reader, compared with reading every passage alone; for every way its best cut-off"); print(best.round(3).to_string()); print("\nas in the public notebooks, by one embedding (they cut at 0.70):"); print(m.xs(("plain".ljust(30), 18)).round(3).to_string()); print("\nand by shared words (they cut at 0.15):"); print(m.xs(("public words".ljust(30), 18)).round(3).to_string())
public = lambda way, cut: r[(r["way"].str.strip() == way) & (r["cut"] == cut)].set_index(["half", "draw"])["points"]; one, two = public("plain", .7), public("public words", .15); print("\nshared words against the embedding, by pretend test:", (two - one).round(2).tolist())
for way in ("pairs: words, plain", "pairs: words, adapter", "pairs: everything"): x = r[(r["way"].str.strip() == way) & (r["cut"] == .4) & (r["cap"] == 18)].set_index(["half", "draw"])["points"]; print(way, "against the two public ways, by pretend test:", (x - one).round(2).tolist(), (x - two).round(2).tolist())

# what a submission needs to learn the pair model again in a few seconds. One embedding saves half the time, so two are taken only if they are clearly better
top = m.xs(18, level="cap")["points"]; score = {w: top[("pairs: " + w).ljust(30)] for w in WAYS}; way = max(score, key=lambda w: score[w].max() - 0.05 * ("plain" in w and "adapter" in w or w == "everything")); cut = float(score[way].idxmax())
use = [n for n in E if n in way or way == "everything"]; formed = "form" in way or way == "everything"; Xs, ys = [], []
for t in tests.values():
    r = t["rows"]; S = P.views(text[r].tolist(), {n: E[n][r] for n in use}); pairs = P.likely(S); fit = (source[r][pairs] == "pool").all(1); pairs = pairs[fit]; X = P.describe(S, pairs); Xs.append(np.concatenate([X, P.differ(shape[r], pairs)], 1) if formed else X); ys.append(key[r][pairs[:, 0]] == key[r][pairs[:, 1]])
np.savez_compressed(path("pairs.npz"), X=np.concatenate(Xs), y=np.concatenate(ys), names=np.array(list(S)), form=formed, cut=cut, cap=18, way=way); say("for a submission:", way, "with cut-off", cut, "and", sum(map(len, ys)), "pairs")
np.savez_compressed(path("tests.npz"), **{f"{n} {h} {s}": t[n] for (h, s), t in tests.items() for n in ("rows", "pairs")}, **{f"{w} | {h} {s}": p.astype(np.float32) for (w, h, s), p in proba.items()}); run.finish()

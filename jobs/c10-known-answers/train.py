"""Does it help to lay a passage next to known answers to the same or a similar prompt?

A model repeats itself: asked the same thing twice, it often picks the same opening, the same examples and the same
phrases. The public pool holds labelled answers to many prompts. So every competition passage is compared with the pool
passages closest to its topic, and a small head learns how much such a likeness says about the author. The head is
always learned on other prompts than the ones it is used on.

Contributors knew the training prompts and wrote for them, but nobody knows the prompts of the hidden test. The honest
number is therefore the one from sources that never aimed at the training prompts.
"""
import multiprocessing as mp
import os, re, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

import groups as G
import resumable
import stack
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C, K, LEAST = len(V.LABELS), 400, 0.12  # pool passages compared with every passage; a pool passage must share at least this much of the topic
csv = os.path.join(resumable.data("name-that-llm"), "train.csv"); _, text, y, prompts = V.load(csv); N, fold = len(y), V.folds(prompts); norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)
names, topic_of = np.unique(prompts, return_inverse=True)

p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "prompt_canon", "source_dataset"]); near = pd.read_parquet(G.find("overlap.parquet")); assert (near["id"].to_numpy() == p["id"].to_numpy()).all()
p["sim"] = near["sim"].to_numpy(); p = p[p["n_words"].between(30, 300) & p["model"].isin(V.LABELS) & ~p["text"].isin(set(text))].reset_index(drop=True)
label = p["model"].map(V.LABELS.index).to_numpy(); asked = p.groupby("prompt_canon").agg(sim=("sim", "mean"), source=("source_dataset", "first")); aimed = asked.groupby("source")["sim"].agg(lambda s: (s >= 0.2).mean())
blind = p["source_dataset"].isin(aimed[aimed < 0.02].index).to_numpy(); say(f"{len(p)} pool passages, {blind.sum()} of them from {int((aimed < 0.02).sum())} sources that did not aim at the training prompts")


# ---- the closest pool passages by topic ----
tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=3, sublinear_tf=True, dtype=np.float32); P = tv.fit_transform(p["text"]); T = tv.transform(text); say("topic words ready")


def closest(rows):
    """For every competition passage the K closest of these pool rows, and how close they are."""
    M = P[rows].T.tocsr()

    def some(a):
        s = np.asarray((T[a:a + 100] @ M).todense()); o = np.argpartition(-s, K, 1)[:, :K]; return rows[o], np.take_along_axis(s, o, 1)
    r = Parallel(4, prefer="threads")(delayed(some)(a) for a in range(0, N, 100)); return np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])


rng = np.random.default_rng(0); found = {"all sources": closest(np.arange(len(p))), "sources that aimed elsewhere": closest(np.flatnonzero(blind))}; say("closest passages found")
other = np.array([rng.choice(np.flatnonzero(topic_of != topic_of[i])) for i in range(N)]); found["control: answers to another prompt"] = (found["all sources"][0][other], found["all sources"][1][other])


# ---- how alike are two passages? ----
words = lambda t: re.findall(r"\w+|[^\w\s]", t.lower()); keep = set(ENGLISH_STOP_WORDS)
VIEWS = {"words": (words, (1, 2)), "phrases": (words, (3, 5)), "style": (lambda t: [w if w in keep or not w[0].isalnum() else "_" + w[-2:] for w in words(t)], (1, 4)), "opening": (lambda t: words(t)[:14], (1, 3))}
use = np.unique(np.concatenate([f[0].ravel() for f in found.values()])); texts = p["text"].to_numpy()[use]; say(len(use), "pool passages take part")


def alike(view):
    """TF-IDF likeness of every passage and its closest pool passages. Phrases are counted by number instead of by name, because a dictionary of all phrases would not fit into memory."""
    cut, span = VIEWS[view]; H = HashingVectorizer(tokenizer=cut, token_pattern=None, lowercase=False, ngram_range=span, n_features=2 ** 23, alternate_sign=False, norm=None, dtype=np.float32); A, B, out = H.transform(texts), H.transform(text), {}
    n = np.bincount(A.indices, minlength=A.shape[1]); weight = np.where(n < 2, 0, np.log((1 + A.shape[0]) / (1 + n)) + 1).astype(np.float32)  # what only one pool passage says tells nothing
    for M in (A, B): M.data = (1 + np.log(M.data)) * weight[M.indices]; normalize(M, copy=False)
    for name, (r, _) in found.items():
        i, j = np.repeat(np.arange(N), K), np.searchsorted(use, r.ravel()); out[name] = np.concatenate([np.asarray(B[i[a:a + 40000]].multiply(A[j[a:a + 40000]]).sum(1)).ravel() for a in range(0, len(i), 40000)]).reshape(N, K).astype(np.float32)
    return view, out


with ProcessPoolExecutor(4, mp.get_context("fork")) as pool: likeness = dict(pool.map(alike, VIEWS))  # fork: all four see the same texts without copying them
say("likeness ready")


def features(name, mixed=False):
    """passages x authors x numbers: how close the best, the best three and all known answers of an author come, in every view, and how many there are."""
    r, s = found[name]; L = label[r]; S = np.stack([s, *[likeness[v][name] for v in VIEWS]], 2); out = np.zeros((N, C, 3 * S.shape[2] + 1))
    for i in range(N):
        ok = s[i] >= LEAST; l, z = L[i][ok], S[i][ok]
        if not len(l): continue
        if mixed: l = rng.permutation(l)
        f = np.full((C, out.shape[2]), np.nan)
        for m in np.unique(l): q = -np.sort(-z[l == m], 0); f[m] = np.r_[q[0], q[:3].mean(0), np.log(np.exp(20 * q).mean(0)) / 20, 0]
        f = np.where(np.isnan(f), np.nanmean(f, 0), f); f[:, -1] = np.log1p(np.bincount(l, minlength=C)); out[i] = f - f.mean(0)  # an author without known answers is neither helped nor punished
    return out


def learn(F, rows, rivals, lam=1e-3):
    """The same weights for all authors, and one constant per author."""
    F, t, ok, d = F[rows], y[rows], rivals[rows], F.shape[2]; one = np.eye(C)[t]

    def loss(v):
        z = norm(np.where(ok, F @ v[:d] + v[d:], -1e9)); g = (np.exp(z) - one) / len(t); return -z[one == 1].mean() + lam * (v[:d] ** 2).sum(), np.r_[np.einsum("nc,ncd->d", g, F) + 2 * lam * v[:d], g.sum(0)]
    return minimize(loss, np.zeros(d + C), jac=True, method="L-BFGS-B").x


def judged(F, inside):
    F, rivals, out = F / (F.std((0, 1)) + 1e-9), V.FAMILY[None] == V.FAMILY[y][:, None] if inside else np.ones((N, C), bool), np.zeros((N, C))
    for k in range(V.N_FOLDS): v = learn(F, np.flatnonzero(fold != k), rivals); out[fold == k] = norm(F[fold == k] @ v[:-C] + v[-C:])
    return out


S = stack.Public(G.find("e11b_oof_rows.csv"), csv); r01 = {k: np.mean([norm(np.load(G.find(f"qwen3-4b-base_{s}_k{k}.npy")).astype(float)) for s in ("stage1", "both")], 0) for k in (1, 2, 4)}; strong = S.inside(r01, 0.2, S.mix(r01, 0.15))
family = {f: np.flatnonzero(np.isin(y, np.flatnonzero(V.FAMILY == k))) for k, f in enumerate(["claude", "gemini", "glm", "gpt"])}; print(f"\npublic system {S.score(S.lp):.4f}, with my 4B reader {S.score(strong):.4f}")
for name, mixed in [(n, False) for n in found] + [("all sources", True)]:
    F = features(name, mixed); every, own = judged(F, False), judged(F, True); r, s = found[name]; same = ((label[r] == y[:, None]) & (s >= LEAST)).sum(1); title = "control: the same with mixed-up labels" if mixed else name
    hit = lambda i: np.mean(np.where(V.FAMILY[None] == V.FAMILY[y[i]][:, None], own[i], -np.inf).argmax(1) == y[i])
    print(f"\n== {title}: {np.mean(same > 0):.2f} of the passages have a known answer by their own author, {np.median(same):.0f} in the middle\n   right among all 18: {V.bacc(y, every.argmax(1)):.3f}; when the company is known: " + ", ".join(f"{f} {hit(i):.3f} (chance {1 / (V.FAMILY == V.FAMILY[y[i[0]]]).sum():.2f})" for f, i in family.items()))
    b = np.digitize(same, [1, 4, 16]); print("   the same by the number of known answers of the author: " + ", ".join(f"{q}: {hit(np.flatnonzero((b == k) & (V.FAMILY[y] < 4))):.3f}" for k, q in enumerate(("0", "1-3", "4-15", "16+")) if ((b == k) & (V.FAMILY[y] < 4)).any()))
    for w in (0.1, 0.2, 0.3, 0.5, 0.8): print(f"   weight {w} inside companies: public system {S.compare(S.inside(own, w), S.lp, 500)}, with my reader {S.compare(S.inside(own, w, strong), strong, 500)}")
    S.both("   on the public system", own); np.save(os.path.join(run.dir, title.replace(":", "").replace(" ", "_") + ".npy"), own.astype(np.float32)); say(title)
run.finish()

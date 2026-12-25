"""How should the passages of the public pool be weighted?

The pool gives every passage a weight w, a product of four parts. My readers use w for the first answer of a group only.
Cheap judges learn 33 easily confused pairs of models from the pool, once per way of weighting it, and are always
tested on the competition's own passages:

w               the pool's weight as it comes
uniform         every passage counts the same
without ...     w with one of its parts divided out: match (punctuation habits), both (sources that hold both siblings),
                source (trust in the source), panel (how many models answered the prompt)
root of w       a softer version of w
like the host   w times how much a passage looks like a competition passage of the same model
cell rate       w times how often a judge trained on competition passages agrees with the labels of that source and model

The last two learn from competition passages, so they are computed again for every fold, without the passages it tests.
"""
import itertools, multiprocessing, os, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import groups as G
import resumable
import style as ST
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); L, K = V.LABELS, V.N_FOLDS
PARTS, C = {"match": "match_weight", "both": "w_both", "source": "src_w", "panel": "panel_w"}, {"word": 10.0, "char": 10.0, "style": 0.03}
FIXED, FOLDED = ["w", "uniform", *(f"without {k}" for k in PARTS), "root of w"], ["like the host", "cell rate"]


def load():
    """Usable pool rows that are not about a training topic, at most 1,500 per source and model."""
    p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "source_dataset", "w", *PARTS.values()])
    sim = pd.read_parquet(G.find("overlap.parquet")); assert (sim["id"].to_numpy() == p["id"].to_numpy()).all()
    p = p[(sim["sim"].to_numpy() < 0.2) & p["n_words"].between(30, 300).to_numpy() & p["model"].isin(L).to_numpy()]
    p = p.sample(frac=1, random_state=0).groupby(["source_dataset", "model"]).head(1500).reset_index(drop=True)
    p["y"], p["s"] = p["model"].map(L.index), pd.factorize(p["source_dataset"])[0]; parts = p[list(PARTS.values())].prod(axis=1)
    say("w is the product of its parts:", bool(np.allclose(parts, p["w"], rtol=0.05)), "| largest relative gap", float((parts / p["w"] - 1).abs().max())); return p


def fit(X, z, w, c):
    """Logistic regression with sample weights. Returns the coefficients, the constant last."""
    t, w = 2.0 * z - 1, w / w.sum() * len(w); n = X.shape[1]

    def loss(b):
        m = t * (X @ b[:n] + b[n]); g = -w * t * expit(-m)
        return (w * np.logaddexp(0, -m)).sum() + b[:n] @ b[:n] / (2 * c), np.r_[X.T @ g + b[:n] / c, g.sum()]

    return minimize(loss, np.zeros(n + 1), jac=True, method="L-BFGS-B", options={"maxiter": 20}).x  # stopping early works as well as more steps, and is faster


def weights(p, H, P, y, fold, prompts):
    """Every way of weighting, one column per way; the ways that learn from competition passages get one column per fold."""
    w = p["w"].clip(0.05, 5).to_numpy(float); W = {"w": w, "uniform": np.ones(len(p)), "root of w": np.sqrt(w)}
    for k, c in PARTS.items(): W[f"without {k}"] = (p["w"] / p[c].clip(1e-3)).clip(0.05, 5).to_numpy(float)
    W = {k: W[k][:, None] for k in FIXED}; yp = p["y"].to_numpy(); _, first, cell, n = np.unique(p["s"].to_numpy() * 18 + yp, return_index=True, return_inverse=True, return_counts=True)

    def one(k):
        i = fold != k
        # how much every pool passage looks like the competition: style and the author, competition against pool
        f = lambda S, a: np.hstack([S, np.eye(18)[a]]); some = np.random.default_rng(k).choice(len(p), min(60_000, len(p)), replace=False)
        m = LogisticRegression(C=0.03, class_weight="balanced", max_iter=500).fit(np.vstack([f(H["style"][i], y[i]), f(P["style"][some], yp[some])]), np.r_[np.ones(i.sum()), np.zeros(len(some))])
        like = np.exp(np.clip(m.decision_function(f(P["style"], yp)), -2, 2))
        # how often three judges trained on competition passages agree with the labels of a source, against how often they are right on passages they did not see
        inner = V.folds(prompts[i]); a, own = np.zeros((len(p), 18)), np.zeros((i.sum(), 18)); norm = lambda s: s - np.logaddexp.reduce(s, 1, keepdims=True)
        for q in ("word", "char"):
            a += norm(LinearSVC(C=0.5).fit(H[q][i], y[i]).decision_function(P[q]))
            for j in range(K): own[inner == j] += norm(LinearSVC(C=0.5).fit(H[q][i][inner != j], y[i][inner != j]).decision_function(H[q][i][inner == j]))
        base = np.array([np.mean(own[y[i] == c].argmax(1) == c) for c in range(18)]); hit = np.bincount(cell, a.argmax(1) == yp) + 20 * base[yp[first]]
        rate = (hit / (n + 20))[cell] / np.maximum(base[yp], 0.02)
        return w * like, w * np.clip(rate, 0.1, 2.0)
    out = Parallel(4, prefer="threads")(delayed(one)(k) for k in range(K))
    for j, name in enumerate(FOLDED): W[name] = np.stack([o[j] for o in out], 1)
    return W


def pair(ab):
    (a, b), (H, P, W, y, fold, yp) = ab, SHARED; h = np.flatnonzero((y == a) | (y == b)); t = (y[h] == a).astype(int); r = np.flatnonzero((yp == a) | (yp == b)); z = (yp[r] == a).astype(int); out = {}
    for way, w in W.items():
        total = np.zeros(len(h))
        for k in C:
            X, T, f = P[k][r], H[k][h], np.zeros(len(h))
            for j in range(w.shape[1]):
                v = w[r, j]; v = v * np.where(z == 1, 0.5 / v[z == 1].sum(), 0.5 / v[z == 0].sum()); m = fit(X, z, v, C[k]); s = T @ m[:-1] + m[-1]; at = slice(None) if w.shape[1] == 1 else fold[h] == j; f[at] = ((s - s.mean()) / s.std())[at]
            total += f / f.std()
        out[way] = total
    return f"{L[a]} / {L[b]}", h, t, out


def report(res, prompts, ways):
    names = np.unique(prompts); rng = np.random.default_rng(V.SEED); draws = [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(200)]; at = np.searchsorted(names, prompts)
    d = pd.DataFrame([{"pair": n, **{w: roc_auc_score(t, o[w]) for w in ways}} for n, h, t, o in res]); d.to_csv(os.path.join(run.dir, "pairs.csv"), index=False); pd.set_option("display.width", 260, "display.max_columns", 40)
    print(d.round(3).to_string(index=False)); boot = {w: np.array([[roc_auc_score(t, o[w], sample_weight=np.maximum(k[at[h]], 1e-9)) for k in draws] for _, h, t, o in res]).mean(0) for w in ways}
    print(f"\nmean AUC over {len(res)} pairs, and the change against the pool's weight w")
    for w in ways:
        g = boot[w] - boot["w"]; print(f"  {w:16s} {d[w].mean():.4f}   {g.mean():+.4f}, 90% range {np.percentile(g, 5):+.4f} to {np.percentile(g, 95):+.4f}")


if __name__ == "__main__":
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold, p, small = V.folds(prompts), load(), int(os.environ.get("NTL_SMOKE", 0)); p = p.head(small or len(p)); say(len(p), "pool rows from", p["s"].nunique(), "sources")
    makers = {"word": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32),
              "char": TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=60_000, dtype=np.float32)}
    chunks, H, P = [p["text"].iloc[a:a + 8000].tolist() for a in range(0, len(p), 8000)], {}, {}
    for k, m in makers.items():
        H[k] = m.fit_transform(text).tocsr(); P[k] = sparse.vstack(Parallel(4)(delayed(m.transform)(c) for c in chunks)).tocsr(); say(k, P[k].shape)
    sc = StandardScaler(); H["style"] = np.clip(sc.fit_transform(ST.style(text)), -5, 5); P["style"] = np.clip(sc.transform(np.vstack(Parallel(4)(delayed(ST.style)(c) for c in chunks))), -5, 5); say("style", P["style"].shape)
    W = weights(p, H, P, y, fold, prompts); say("weights ready"); print("share of the total weight held by the heaviest tenth of the passages:", {k: round(float(np.sort(v[:, 0])[-len(p) // 10:].sum() / v[:, 0].sum()), 2) for k, v in W.items()})
    fam = V.FAMILY; pairs = [(a, b) for a, b in itertools.combinations(range(18), 2) if fam[a] == fam[b]]
    pairs += [(L.index(a), L.index(b)) for a, b in (("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "kimi-k3"), ("claude-opus-5", "glm-5.3"), ("gpt-5.5", "kimi-k3"), ("gpt-5.5", "qwen3.8-max"))]
    SHARED = H, P, W, y, fold, p["y"].to_numpy()
    with multiprocessing.get_context("fork").Pool(4) as pool:  # forked workers share the big matrices
        res = pool.map(pair, pairs[:4] if small else pairs, chunksize=1)
    say("pairs done"); report(res, prompts, list(W)); say("done"); run.finish()

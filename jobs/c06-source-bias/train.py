"""Do public passages teach the habits of a model, or the habits of the source they came from?

Some public sources hold only one of two sibling models. A judge that sees them can learn to recognise the source instead
of the model. The same passages are used here in four ways, always tested on the competition's own passages:

as it comes   every usable passage, both models with the same total weight
offset        the judge is told how common each model is in the source of a passage, so the source explains itself
weighted      only sources that hold both models, with equal weight for both inside every source
same prompt   only prompts that both models answered, with equal weight for both inside every prompt
"""
import itertools, multiprocessing, os, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import groups as G
import resumable
import style as ST
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); L = V.LABELS
WAYS, C = ["as it comes", "offset", "weighted", "same prompt"], {"word": 10.0, "char": 10.0, "style": 0.03}


def load():
    """Usable pool rows that are not about a training topic, at most 1,500 per source and model."""
    p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "source_dataset", "prompt_canon", "w"])
    sim = pd.read_parquet(G.find("overlap.parquet")); assert (sim["id"].to_numpy() == p["id"].to_numpy()).all()
    p = p[(sim["sim"].to_numpy() < 0.2) & p["n_words"].between(30, 300).to_numpy() & p["model"].isin(L).to_numpy()].reset_index(drop=True)
    p["y"], p["s"], p["q"] = p["model"].map(L.index), pd.factorize(p["source_dataset"])[0], pd.factorize(p["prompt_canon"])[0]
    size = p.groupby("q")["q"].transform("size"); loose = (p["q"] < 0) | (size > 60)  # one huge "prompt" is really a pile of unknown ones
    p.loc[loose, "q"] = p["q"].max() + 1 + np.arange(int(loose.sum()))
    order = np.random.default_rng(0).random(p["q"].max() + 1)[p["q"]]  # by prompt, so that siblings stay together
    return p.assign(order=order).sort_values(["s", "y", "order"]).groupby(["s", "y"]).head(1500).drop(columns="order").reset_index(drop=True)


def fit(X, z, w, c, offset=0.0, start=None):
    """Logistic regression with a known offset per row. Returns the coefficients, the constant last."""
    t, w = 2.0 * z - 1, w / w.sum() * len(w); n = X.shape[1]

    def loss(b):
        m = t * (X @ b[:n] + b[n] + offset); g = -w * t * expit(-m)
        return (w * np.logaddexp(0, -m)).sum() + b[:n] @ b[:n] / (2 * c), np.r_[X.T @ g + b[:n] / c, g.sum()]

    return minimize(loss, np.zeros(n + 1) if start is None else start, jac=True, method="L-BFGS-B", options={"maxiter": 20 if start is None else 10}).x  # few steps: stopping early works as well as more, and is faster


def per_group(g, z, w):
    """Weight of each of the two models inside the group (a source or a prompt) of every row."""
    k = g.max() + 1; a, b = np.bincount(g, w * z, k), np.bincount(g, w * (1 - z), k)
    return a[g], b[g]


def recipe(way, z, w, s, q):
    """Weights and offsets of the rows for one way of using the pool."""
    if way == "as it comes":
        return w * np.where(z == 1, 0.5 / w[z == 1].sum(), 0.5 / w[z == 0].sum()), 0.0
    a, b = per_group(q if way == "same prompt" else s, z, w); both = (a > 0) & (b > 0)
    if way == "offset":
        return w * both, np.where(both, np.log(np.maximum(a, 1e-9) / np.maximum(b, 1e-9)), 0.0)
    return np.where(both, w * np.minimum(a, b) / np.where(z == 1, np.maximum(a, 1e-9), np.maximum(b, 1e-9)), 0.0), 0.0


def pair(ab):
    (a, b), (H, P, y, fold, p) = ab, SHARED; h = np.flatnonzero((y == a) | (y == b)); t = (y[h] == a).astype(int); r = np.flatnonzero((p["y"] == a) | (p["y"] == b)); d = p.iloc[r]
    z, w, s, q = (d["y"].to_numpy() == a).astype(int), d["w"].clip(0.05, 5).to_numpy(float), d["s"].to_numpy(), d["q"].to_numpy(); out = {}
    for way in WAYS:
        v, o = recipe(way, z, w, s, q); u = v > 0; o = o[u] if np.ndim(o) else 0.0; pool, mixed = np.zeros(len(h)), np.zeros(len(h))
        if min(z[u].sum(), (1 - z[u]).sum()) < 50: continue
        for k in C:
            X, T = P[k][r[u]], H[k][h]; m0 = m = fit(X, z[u], v[u], C[k], o); f = T @ m[:-1] + m[-1]; pool += f / f.std()
            for j in range(V.N_FOLDS):  # with the competition's own passages added: together they weigh as much as the pool
                i, e = fold[h] != j, fold[h] == j; M = sparse.vstack([X, T[i]]).tocsr() if sparse.issparse(X) else np.vstack([X, T[i]])
                m = fit(M, np.r_[z[u], t[i]], np.r_[v[u] / v[u].sum(), np.full(i.sum(), 1 / i.sum())], C[k], np.r_[o, np.zeros(i.sum())] if np.ndim(o) else 0.0, m0)
                f = T @ m[:-1] + m[-1]; mixed[e] += (f[e] - f[i].mean()) / f[i].std()
        out[way] = (pool, mixed, int(u.sum()))
    return f"{L[a]} / {L[b]}", h, t, out


def report(res, prompts):
    names = np.unique(prompts); rng = np.random.default_rng(V.SEED); draws = [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(200)]
    at = np.searchsorted(names, prompts); rows, boot = [], {(w, m): [] for w in WAYS for m in (0, 1)}
    for name, h, t, out in res:
        row = {"pair": name}
        for w in WAYS:
            for m, tag in ((0, ""), (1, " + own")):
                f = out.get(w, out["as it comes"])[m]; row[w + tag] = roc_auc_score(t, f)
                boot[w, m].append([roc_auc_score(t, f, sample_weight=np.maximum(d[at[h]], 1e-9)) for d in draws])
            row[w + " rows"] = out[w][2] if w in out else 0
        rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(run.dir, "pairs.csv"), index=False); pd.set_option("display.width", 260, "display.max_columns", 40)
    print(d[["pair"] + WAYS + [w + " + own" for w in WAYS] + [w + " rows" for w in WAYS]].round(3).to_string(index=False))
    for m, tag in ((0, "pool only"), (1, "pool and competition passages")):
        base = np.array(boot["as it comes", m]).mean(0); print(f"\n{tag}: mean AUC over {len(res)} pairs")
        for w in WAYS:
            g = np.array(boot[w, m]).mean(0) - base; print(f"  {w:12s} {d[w + (' + own' if m else '')].mean():.4f}   change {g.mean():+.4f}, 90% range {np.percentile(g, 5):+.4f} to {np.percentile(g, 95):+.4f}")


if __name__ == "__main__":
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold, p = V.folds(prompts), load(); say(len(p), "pool rows from", p["s"].nunique(), "sources")
    makers = {"word": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32),
              "char": TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=60_000, dtype=np.float32)}
    chunks, H, P = [p["text"].iloc[a:a + 8000].tolist() for a in range(0, len(p), 8000)], {}, {}
    for k, m in makers.items():
        H[k] = m.fit_transform(text).tocsr(); P[k] = sparse.vstack(Parallel(4)(delayed(m.transform)(c) for c in chunks)).tocsr(); say(k, P[k].shape)
    sc = StandardScaler(); H["style"] = np.clip(sc.fit_transform(ST.style(text)), -5, 5); P["style"] = np.clip(sc.transform(np.vstack(Parallel(4)(delayed(ST.style)(c) for c in chunks))), -5, 5); say("style", P["style"].shape)
    fam = V.FAMILY; pairs = [(a, b) for a, b in itertools.combinations(range(18), 2) if fam[a] == fam[b]]
    pairs += [(L.index(a), L.index(b)) for a, b in (("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "kimi-k3"), ("claude-opus-5", "glm-5.3"), ("gpt-5.5", "kimi-k3"), ("gpt-5.5", "qwen3.8-max"))]
    SHARED = H, P, y, fold, p[["y", "s", "q", "w"]]
    with multiprocessing.get_context("fork").Pool(4) as pool:  # forked workers share the big matrices
        res = pool.map(pair, pairs, chunksize=1)
    say("pairs done"); report(res, prompts); say("done"); run.finish()

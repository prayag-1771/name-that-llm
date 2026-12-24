"""Audit of the public Open Pool: what is in it, and which rows answer the same prompts as our training data.

Training on answers to a validation prompt would make validation scores look better than they are,
so those rows have to be found before the pool is used.
"""
import glob, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

import resumable
import validate as V

run, t0 = resumable.Run(), time.time()
say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
pool = pd.read_parquet(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)[0])
say("rows", len(pool)); print(pool.dtypes.to_string())
print(pool.describe(include="number").T.round(3).to_string())
for c in pool.columns:
    if pool[c].nunique(dropna=False) <= 25:
        print("--", c, pool[c].value_counts(dropna=False).to_dict())
pool["text"] = pool["text"].fillna("").astype(str)
say("line breaks", round(pool.text.str.contains("\n").mean(), 4), "markdown", round(pool.text.str.contains(r"\*\*|^#|`", regex=True).mean(), 4),
    "duplicate texts", int(pool.text.duplicated().sum()), "exact copies of train rows", int(pool.text.isin(set(text)).sum()))
print("distinct prompts", pool["prompt_canon"].nunique(), "rows without a prompt", int(pool["prompt_canon"].isna().sum()))
print("answers per prompt", pool.groupby("prompt_canon").size().describe().round(1).to_dict())

# topic words only, so that similarity means "same subject"
tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=3, sublinear_tf=True, dtype=np.float32)
P = tv.fit_transform(pool.text); T = tv.transform(text); say("vectorised", P.shape)
names = np.array(sorted(set(prompts))); col = np.searchsorted(names, prompts)
G = sparse.csr_matrix((np.ones(len(y), np.float32), (col, np.arange(len(y)))), (len(names), len(y)))
S = np.asarray((G @ T).todense(), np.float32); size = np.bincount(col)


def unit(a): return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


# calibration: how similar is a training answer to its own prompt (itself left out) and to the closest other prompt?
C = unit(S); sims = T @ C.T
own = np.array([float((T[i] @ unit(S[col[i]][None] - T[i].toarray()).T)[0, 0]) for i in range(len(y))])
other = sims.copy(); other[np.arange(len(y)), col] = -1; other = other.max(1)
q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
print("same prompt  ", dict(zip(q, np.percentile(own, q).round(3)))); print("closest other", dict(zip(q, np.percentile(other, q).round(3))))
best = np.empty(len(pool), np.float32); who = np.empty(len(pool), np.int16)
for a in range(0, len(pool), 50_000):
    m = P[a:a + 50_000] @ C.T; best[a:a + 50_000], who[a:a + 50_000] = m.max(1), m.argmax(1)
say("pool similarity to closest train prompt", dict(zip(q, np.percentile(best, q).round(3))))
for thr in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
    k = best >= thr; print(f"threshold {thr}: {int(k.sum())} rows, {len(set(who[k]))} train prompts, keeps {np.mean(own >= thr):.3f} of true pairs, wrongly flags {np.mean(other >= thr):.3f}")
pool["sim"], pool["train_prompt"] = best, names[who]
g = pool.groupby("prompt_canon").agg(n=("sim", "size"), sim=("sim", "mean"), hit=("train_prompt", lambda s: s.mode().iloc[0])).sort_values("sim", ascending=False)
print("prompts by mean similarity:", {thr: int((g.sim >= thr).sum()) for thr in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)})
for p, r in g[g.n >= 3].iloc[[0, 5, 20, 50, 100, 200, 400, 800]].iterrows():
    print(round(r.sim, 3), r.n, r.hit, "| POOL PROMPT:", str(p)[:160].replace("\n", " "), "| TRAIN ANSWER:", text[int(np.flatnonzero(prompts == r.hit)[0])][:110])
key = "id" if "id" in pool else pool.columns[0]
pool[[key, "sim", "train_prompt"]].to_parquet(os.path.join(run.dir, "overlap.parquet"), index=False)
say("done"); run.finish()

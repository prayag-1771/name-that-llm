"""Which pool sources show the same differences between sibling models as the host's own data?

Every judge here is trained on the competition data only. For a pair of siblings, say Gemini 3.7 and 3.8 Flash, a
source is trustworthy if the judge can tell its two labels apart about as well as it can on the host's own passages.
A value near 0.5 means the labels are mixed up, or the texts were made with other settings.
"""
import itertools, os, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import groups as G
import resumable
import style as ST
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); L = V.LABELS
pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 400, "display.max_columns", 40)
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold = V.folds(prompts)
p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "source_dataset", "gen_reasoning", "gen_route", "w"])
p = p[p["n_words"].between(30, 300) & p["model"].isin(L)].reset_index(drop=True); p["y"] = p["model"].map(L.index); p["source"] = p["source_dataset"].astype(str)
CAP = 1500; keep = [np.random.default_rng(0).permutation(i)[:CAP] for i in p.groupby(["source", "model"]).indices.values()]; p = p.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
say(len(p), "pool rows after keeping at most", CAP, "per source and model")

makers = {"word": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32),
          "char": TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=120_000, dtype=np.float32)}
chunks = [p["text"].iloc[a:a + 8000].tolist() for a in range(0, len(p), 8000)]; H, P = {}, {}
for k, m in makers.items():
    H[k] = m.fit_transform(text).tocsr(); P[k] = sparse.vstack(Parallel(4)(delayed(m.transform)(c) for c in chunks)).tocsr(); say(k, P[k].shape)
sc = StandardScaler(); H["style"] = np.clip(sc.fit_transform(ST.style(text)), -5, 5); P["style"] = np.clip(sc.transform(np.vstack(Parallel(4)(delayed(ST.style)(c) for c in chunks))), -5, 5); say("style", P["style"].shape)
KIND = {"word": lambda: LinearSVC(C=0.5), "char": lambda: LinearSVC(C=0.5), "style": lambda: LogisticRegression(C=0.03, max_iter=2000)}


def judge(train, rows, t, tests):
    """Average of three classifiers trained on `rows`; scores for every (matrices, rows) in `tests`."""
    out = [np.zeros(len(r)) for _, r in tests]
    for k in KIND:
        m = KIND[k]().fit(train[k][rows], t); s0 = m.decision_function(train[k][rows]).std() + 1e-9
        for j, (M, r) in enumerate(tests):
            if len(r): out[j] += m.decision_function(M[k][r]) / s0
    return out


def pair(a, b):
    h = np.flatnonzero((y == a) | (y == b)); t = (y[h] == a).astype(int); own = np.zeros(len(h))
    for k in range(V.N_FOLDS): tr, te = fold[h] != k, fold[h] == k; own[te] = judge(H, h[tr], t[tr], [(H, h[te])])[0]
    q = np.flatnonzero((p["y"] == a) | (p["y"] == b)); s = judge(H, h, t, [(P, q)])[0]; z = (p["y"].to_numpy()[q] == a).astype(int); src = p["source"].to_numpy()[q]; rows = []
    for name in np.unique(src):
        i = src == name; n1, n0 = int(z[i].sum()), int((1 - z[i]).sum())
        if min(n1, n0) < 60: continue
        r = {"pair": f"{L[a]} / {L[b]}", "source": name, "n_a": n1, "n_b": n0, "auc_in_source": roc_auc_score(z[i], s[i]), "auc_host": roc_auc_score(t, own)}
        if min(n1, n0) >= 250: r["teaches_host_auc"] = roc_auc_score(t, judge(P, q[i], z[i], [(H, h)])[0])
        rows.append(r)
    return rows


fam = V.FAMILY; pairs = [(a, b) for a, b in itertools.combinations(range(18), 2) if fam[a] == fam[b]] + [(L.index("claude-fable-5"), L.index(m)) for m in ("glm-5.3", "glm-5.3-flash", "kimi-k3")] + [(L.index("gpt-5.5"), L.index("kimi-k3"))]
res = pd.DataFrame(sum(Parallel(4, prefer="threads")(delayed(pair)(a, b) for a, b in pairs), [])); res.to_csv(os.path.join(run.dir, "pairs.csv"), index=False); say("pairs done", len(res))
for name, d in res.groupby("pair", sort=False):
    print(f"\n{name}: judge on the host's own passages {d['auc_host'].iloc[0]:.3f}"); print(d.drop(columns=["pair", "auc_host"]).sort_values("n_a", ascending=False).head(16).round(3).to_string(index=False))

print("\n== how often the 18-way judge, trained on host data only, agrees with the label, relative to its hit rate on host data")
full, own = np.zeros((len(p), 18)), np.zeros((len(y), 18))
for k in KIND:
    m = KIND[k]().fit(H[k], y); full += (lambda s: s - np.logaddexp.reduce(s, 1, keepdims=True))(m.decision_function(P[k]))
    for f in range(V.N_FOLDS): own[fold == f] += (lambda s: s - np.logaddexp.reduce(s, 1, keepdims=True))(KIND[k]().fit(H[k][fold != f], y[fold != f]).decision_function(H[k][fold == f]))
base = np.array([np.mean(own[y == c].argmax(1) == c) for c in range(18)]); p["hit"] = full.argmax(1) == p["y"]; p["fam_hit"] = fam[full.argmax(1)] == fam[p["y"]]
p["rel"] = p["hit"] / base[p["y"]]; print("host hit rates", dict(zip(L, base.round(2))))
for by in (["source"], ["model", "gen_route"], ["model", "gen_reasoning"]):
    d = p.groupby(by, dropna=False).agg(rows=("hit", "size"), relative_hit=("rel", "mean"), family_right=("fam_hit", "mean"), weight=("w", "median")); print(d[d["rows"] >= 150].sort_values(by if len(by) > 1 else "relative_hit").round(3).to_string())
p.drop(columns="text").to_parquet(os.path.join(run.dir, "audit.parquet"), index=False); say("done"); run.finish()

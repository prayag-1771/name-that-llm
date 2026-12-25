"""Does the public pool cover the topics of the hidden test? Judged from the training topics and the visible test rows."""
import csv, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

import groups as G
import resumable
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
pd.set_option("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 200, "display.max_columns", 40)
root = resumable.data("name-that-llm"); _, text, y, prompts = V.load(os.path.join(root, "train.csv"))
test = [r["text"] for r in csv.DictReader(open(os.path.join(root, "test.csv"), encoding="utf-8"))]
p = pd.read_parquet(G.find("ntl_open_pool.parquet")); sim = pd.read_parquet(G.find("overlap.parquet")); assert (sim["id"].to_numpy() == p["id"].to_numpy()).all()
p["sim"], p["topic"] = sim["sim"].to_numpy(), sim["train_prompt"].to_numpy(); say(len(p), "rows, columns:", list(p.columns))
flags = [c for c in p.columns if c.startswith("flag")]; print(p[flags].astype(float).mean().round(4).to_dict())

tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=3, sublinear_tf=True, dtype=np.float32)
P, T, Q = tv.fit_transform(p["text"]), tv.transform(text), tv.transform(test); names = np.array(sorted(set(prompts))); col = np.searchsorted(names, prompts); say("vectorised", P.shape)

print("\n== the visible test passages: closest pool passages")
for k, t in enumerate(test):
    s = np.asarray((P @ Q[k].T).todense()).ravel(); o = np.argsort(-s)[:6]; print("*", t[:110], "| rows at 0.2/0.3/0.4:", [int((s >= c).sum()) for c in (0.2, 0.3, 0.4)], "prompts at 0.3:", p["prompt_canon"][s >= 0.3].nunique())
    for i in o: print("   ", round(float(s[i]), 2), p["source_dataset"].iloc[i], "|", str(p["prompt_canon"].iloc[i])[:120].replace("\n", " "), "|", p["text"].iloc[i][:90])

print("\n== by single passages: rows and prompts within reach, the way it would work for a test passage")
got = []
for a in range(0, len(text), 270):
    m = (T[a:a + 270] @ P.T).tocsr()
    for r in range(m.shape[0]):
        v = m.data[m.indptr[r]:m.indptr[r + 1]]; got.append([(v >= c).sum() for c in (0.2, 0.25, 0.3, 0.4)])
got = np.array(got); print("rows found per training passage, percentiles 0 10 25 50 75 90 100:"); [print("  similarity", c, np.percentile(got[:, k], [0, 10, 25, 50, 75, 90, 100]).round().tolist()) for k, c in enumerate((0.2, 0.25, 0.3, 0.4))]
say("done with single passages")

print("\n== by source: how much of it is about training topics, and how many training topics it covers")
g = p.groupby("prompt_canon").agg(sim=("sim", "mean"), topic=("topic", lambda s: s.mode().iloc[0]), source=("source_dataset", "first"), rows=("sim", "size"))
t = g.groupby("source").agg(prompts=("sim", "size"), rows=("rows", "sum"), near_share=("sim", lambda s: float((s >= 0.2).mean())), near_prompts=("sim", lambda s: int((s >= 0.2).sum())))
t["train_topics_covered"] = g[g["sim"] >= 0.2].groupby("source")["topic"].nunique(); print(t.sort_values("prompts", ascending=False).fillna(0).round(4).head(60).to_string())
c = g[g["sim"] >= 0.2].groupby("topic").agg(prompts=("sim", "size"), sources=("source", "nunique"), rows=("rows", "sum")); print("training topics with any near pool prompt:", len(c), "of", len(names)); print(c.describe().round(1).to_string())
low = t[(t["near_share"] < 0.02) & (t["prompts"] >= 200)].index; z = g[(g["sim"] >= 0.2) & g["source"].isin(low)]; print("sources with under 2% near prompts:", len(low), "with", int(t.loc[low, "prompts"].sum()), "prompts; they still cover", z["topic"].nunique(), "of", len(names), "training topics")
rng = np.random.default_rng(0); near = g[g["sim"] >= 0.2]
for k in rng.choice(names, 14, replace=False):
    n = near[near["topic"] == k].sort_values("sim", ascending=False); print("*", k, text[int(np.flatnonzero(prompts == k)[0])][:100]); [print("     ", round(r["sim"], 2), r["source"], "|", str(q)[:150].replace("\n", " ")) for q, r in n.head(4).iterrows()]

print("\n== do training prompts repeat topics among themselves?")
M = sparse.csr_matrix((np.ones(len(col), np.float32), (col, np.arange(len(col)))), (len(names), len(col))); S = np.asarray((M @ T).todense()); S /= np.linalg.norm(S, axis=1, keepdims=True)
W = S @ S.T; i, j = np.triu_indices(len(names), 1); o = np.argsort(-W[i, j])[:12]
for k in o: print("  ", round(float(W[i[k], j[k]]), 2), names[i[k]], text[int(np.flatnonzero(prompts == names[i[k]])[0])][:80], "||", names[j[k]], text[int(np.flatnonzero(prompts == names[j[k]])[0])][:80])

print("\n== prompts written like the host's? a random sample by evidence"); print(p["prompt_evidence"].value_counts().to_string())
for q in rng.choice(p.loc[p["prompt_evidence"].isin(["prompt_text", "own_bank"]), "prompt_canon"].unique(), 40, replace=False): print("  *", str(q)[:230].replace("\n", " "))
for c in ("gen_reasoning", "gen_route", "gen_temperature", "register", "style"):
    if c in p: print(c, p[c].value_counts(dropna=False).head(12).to_dict())
say("done"); run.finish()

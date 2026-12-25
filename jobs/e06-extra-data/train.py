"""Extra training passages that the Open Pool does not hold yet: siblings that answered the same prompts.

Every passage goes through the pool's checks: one paragraph, 30 to 300 words, and not about a training topic. The pool
holds parts of some sets, for example the answers of two of three siblings. Those copies are listed in replaced.csv, so
that every set can be used whole. Weights favour the punctuation habits of the competition's own passages.
"""
import os, re, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

import groups as G
import resumable
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
clean = lambda s: re.sub(r"\s+", " ", str(s)).strip()
key = lambda s: s.map(lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip())


def sets():
    """One table per public set, with the columns text, model and prompt_id."""
    a = pd.read_csv(G.find("train_competition_format.csv"), encoding="utf-8-sig")
    yield "alisheryusufov/name-that-llm-13k-api-responses-with-provenance", a
    yield "ghazarosbarseghyan91/ntl-host-gpt56-siblings", pd.read_csv(G.find("ntl_host_gpt56_siblings.csv"), encoding="utf-8-sig")
    for f in ("synth_gemini_aug.parquet", "synth_gemini_aug_v2.parquet"):
        yield "colajia/ntllm-vertex-gemini-aug", pd.read_parquet(G.find(f))


def match(d, own):
    """Weight of every passage so that its set shows long dashes and curly quotes as often as the competition's passages do."""
    cell = lambda t: t.str.contains("—").astype(int) * 2 + t.str.contains("[‘’“”]").astype(int); w = np.ones(len(d))
    for m in d["model"].unique():
        i = (d["model"] == m).to_numpy(); c = cell(d["text"][i]).to_numpy(); share = lambda x: (np.bincount(x, minlength=4) + 0.5) / (len(x) + 2)
        v = np.clip((share(cell(own.loc[own["model"] == m, "text"]).to_numpy()) / share(c))[c], 0.1, 5); w[i] = v / v.mean()
    return w


own = pd.read_csv(os.path.join(resumable.data("name-that-llm"), "train.csv")); names = np.unique(own["prompt_id"])
pool = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "source_dataset", "model"]); pool["text"] = pool["text"].fillna("").astype(str); pool["key"] = key(pool["text"]); known, seen = set(pool["key"]), set(key(own["text"])); say(len(pool), "pool passages")
words = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=3, sublinear_tf=True, dtype=np.float32).fit(pool["text"])  # the topic check of the pool audit
T = words.transform(own["text"]); S = np.asarray((sparse.csr_matrix((np.ones(len(own), np.float32), (np.searchsorted(names, own["prompt_id"]), np.arange(len(own))))) @ T).todense()); S /= np.linalg.norm(S, axis=1, keepdims=True); say("topic words ready")
out = []
for name, d in sets():
    d = pd.DataFrame({"text": d["text"].map(clean), "model": d["model"], "prompt_canon": name + " " + d["prompt_id"].astype(str), "source_dataset": name, "raw": d["text"].astype(str)}); n = [len(d)]
    d["n_words"] = d["text"].str.split().str.len(); d = d[d["model"].isin(V.LABELS) & d["n_words"].between(30, 300) & ~d["raw"].str.contains(r"\n|\*\*|^#|`", regex=True)]; n.append(len(d))
    d["key"] = key(d["text"]); d = d[~d["key"].isin(seen)].drop_duplicates("key"); seen |= set(d["key"]); n.append(len(d)); n.append(int((~d["key"].isin(known)).sum()))
    d["sim"] = np.asarray(words.transform(d["text"]) @ S.T).max(1) if len(d) else []; d = d[d["sim"] < 0.2].reset_index(drop=True); n.append(len(d)); d["w"] = 0.8 * match(d, own); out.append(d)
    say(f"{name}: {n[0]} passages, {n[1]} in the right form, {n[2]} different ones ({n[3]} not in the pool), {n[4]} not about a training topic"); print("   ", d["model"].value_counts().to_dict())
    dash = d.assign(x=d["text"].str.contains("—")).groupby("model").apply(lambda g: pd.Series({"set": g["x"].mean(), "weighted": np.average(g["x"], weights=g["w"]), "competition": own.loc[own["model"] == g.name, "text"].str.contains("—").mean()}), include_groups=False); print(dash.round(2).T.to_string())
d = pd.concat(out, ignore_index=True); copies = pool[pool["key"].isin(set(d["key"]))]; copies[["id"]].to_csv(os.path.join(run.dir, "replaced.csv"), index=False)
say(len(copies), "copies in the pool are replaced:"); print(copies.groupby(["source_dataset", "model"]).size().unstack(fill_value=0).T.to_string()); d["id"] = [f"extra-{i}" for i in range(len(d))]; size = d.groupby("prompt_canon")["model"].transform("nunique")
d[["id", "text", "model", "w", "n_words", "prompt_canon", "source_dataset", "sim"]].to_parquet(os.path.join(run.dir, "extra.parquet"), index=False)
say(len(d), "extra passages,", int((size > 1).sum()), "of them with a sibling or rival that answered the same prompt"); print(d.groupby("model").size().to_dict())
# the pool holds only leftovers of this collection: do its two labels come from the same original sets?
c = pd.read_csv(G.find("ntl-gemini-flash-37-38-collection/passages.csv")).merge(pd.read_csv(G.find("ntl-gemini-flash-37-38-collection/provenance.csv")), on="id"); c["key"] = key(c["text"]); q = set(pool.loc[pool["source_dataset"].str.startswith("tongyuexiao"), "key"])
print("origin of the pool's tongyuexiao rows:\n", c[c["key"].isin(q)].groupby(["source", "model"]).size().unstack(fill_value=0).to_string()); run.finish()

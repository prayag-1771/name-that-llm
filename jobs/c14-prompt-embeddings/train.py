"""Describes passages by two public embeddings, to find out later which answers share a prompt.

The readers of the best public notebooks see a passage next to other answers to the same prompt, but the hidden test does
not say which answers those are. The notebooks join answers with a Qwen3-Embedding-8B similarity above 0.70, and that also
joins many answers to different prompts. This job only computes the embeddings, once as published and once with stupidxie's
public prompt adapter. What to make of them is tried on a free CPU (jobs/c15-prompt-groups).

Three kinds of passages with known prompts: all training passages, answers to prompts of the public pool that are not about
a training topic, and answers to newer prompts.
"""
import json, os, time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import grouping as R
import groups as G
import resumable
import split
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n)
env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d)); MODEL, POOL, NEW, TOKENS = env("MODEL", "Qwen/Qwen3-Embedding-8B"), env("POOL", 2400), env("NEW", 250), env("TOKENS", 8192); devs = [d for d in env("DEVICES", "").split(",") if d] or None


def some(d, n, seed):
    """One to four answers, each by a different model, to n prompts. Prompts that say nearly the same are taken only once."""
    d = d.sample(frac=1, random_state=seed).drop_duplicates("text").drop_duplicates(["key", "model"]); size = d.groupby("key").size(); keys = np.random.default_rng(seed).permutation(np.sort(size.index[size >= 4].to_numpy(str)))[:2 * n]
    X = TfidfVectorizer(sublinear_tf=True, stop_words="english", dtype=np.float32).fit_transform(keys if "prompt" not in d else d.drop_duplicates("key").set_index("key")["prompt"].loc[keys]); S, take = X @ X.T, []
    for i in range(len(keys)):
        if len(take) < n and (not take or S[i, take].max() < 0.5): take.append(i)
    keys = keys[take]; many = pd.Series(np.random.default_rng(seed + 1).integers(1, 5, len(keys)), index=keys); d = d[d["key"].isin(keys)]; return d[d.groupby("key").cumcount() < d["key"].map(many)]


if not run.is_done("texts"):
    ids, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); train = pd.DataFrame({"source": "training", "key": prompts, "model": np.array(V.LABELS)[y], "text": text})
    p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "prompt_canon", "flag_near_train_prompt"]); near = pd.read_parquet(G.find("overlap.parquet")); assert (near["id"].to_numpy() == p["id"].to_numpy()).all()
    p = p[(near["sim"].to_numpy() < 0.2) & ~p["flag_near_train_prompt"].fillna(False).astype(bool).to_numpy() & p["n_words"].between(36, 274).to_numpy() & (p["prompt_canon"].fillna("") != "").to_numpy() & ~p["text"].isin(set(text)).to_numpy()].rename(columns={"prompt_canon": "key"}); p = some(p, POOL, 1); p["source"] = "pool"
    q = pd.read_csv(G.find("outside_passages.csv"), dtype={"prompt_id": str}).rename(columns={"prompt_id": "key"}); q = some(q[~q["text"].isin(set(p["text"]) | set(text))], NEW, 2); q["source"] = "newer"
    d = pd.concat([train, p, q])[["source", "key", "model", "text"]].reset_index(drop=True); d["key"] = d["source"] + " " + d["key"].astype(str); d.to_parquet(path("texts.parquet")); say({s: (len(x), x["key"].nunique()) for s, x in d.groupby("source")}, "passages and prompts"); run.mark_done("texts")
d = pd.read_parquet(path("texts.parquet"))

m = split.Split(MODEL, devs=devs); end = m.tok("hello")["input_ids"][-1]; end = end if end != m.tok("hello", add_special_tokens=False)["input_ids"][-1] else m.tok.eos_token_id; seqs = [x if x and x[-1] == end else x + [end] for x in m.tok(d["text"].tolist())["input_ids"]]
say("model ready,", sum(map(len, seqs)), "word pieces; a text ends with", m.tok.convert_ids_to_tokens(end))
if not run.is_done("plain"): e = m.read(seqs, split.last(seqs), TOKENS); np.save(path("plain.npy"), e.astype(np.float16)); say("read as published"); run.mark_done("plain")
if not run.is_done("adapter"):
    f = G.find("prompt_emb_q8_soup50/**/adapter_model.safetensors"); how = json.load(open(os.path.join(os.path.dirname(f), "adapter_config.json"))); print({k: how.get(k) for k in ("r", "lora_alpha", "target_modules", "use_rslora", "task_type")})
    rest = m.version("prompt", f, how["lora_alpha"] / how["r"]); assert not rest, list(rest)[:3]; m.merge(["prompt"]); e = m.read(seqs, split.last(seqs), TOKENS); np.save(path("adapter.npy"), e.astype(np.float16)); say("read with the prompt adapter"); run.mark_done("adapter")

key = pd.factorize(d["key"])[0]; rng = np.random.default_rng(0); rows = np.concatenate([np.flatnonzero(d["source"] != "training")] + [rng.permutation(np.flatnonzero(key == k))[:rng.integers(1, 5)] for k in np.unique(key[d["source"] == "training"])]); rows = rows[rng.permutation(len(rows))[:4000]]
for name, cuts in (("plain", (.7,)), ("adapter", (.6,))):  # the rest is tried on a CPU
    e = np.load(path(name + ".npy"))[rows].astype(np.float32); S = e @ e.T
    for cut in cuts: print(name, "similarity above", cut, "in a test of", len(rows), "passages:", R.quality(R.link(S, cut, 18), key[rows]), flush=True)
run.finish()

"""How well can we tell which test passages share a prompt? Measured on pool passages laid out like the hidden test."""
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import grouping as R
import groups as G
import resumable

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["text", "model", "prompt_canon", "n_words", "prompt_evidence"])
p = p[p["n_words"].between(40, 250) & p["prompt_evidence"].isin(["prompt_text", "own_bank"])]  # prompts that are known for sure
size = p.groupby("prompt_canon")["text"].transform("size"); p = p[(size >= 2) & (size <= 60)]; say(len(p), "passages,", p["prompt_canon"].nunique(), "prompts")


def fake_test(seed, share_of_pairs, n=4000):
    rng = np.random.default_rng(seed); names = rng.permutation(p["prompt_canon"].unique()); rows = p.groupby("prompt_canon").indices; out = []
    for k in names:
        i = rng.permutation(rows[k]); two = rng.random() < share_of_pairs
        out += i[:2].tolist() if two and p["model"].iloc[i[0]] != p["model"].iloc[i[1]] else i[:1].tolist()
        if len(out) >= n: break
    q = p.iloc[rng.permutation(out)]; return q["text"].tolist(), pd.factorize(q["prompt_canon"])[0]


tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left"); net = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float32).eval()


def embed(texts):
    ask = "Instruct: Identify the writing prompt that this passage answers\nQuery: "; o = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), 1024), np.float32)
    with torch.no_grad():
        for a in range(0, len(o), 32):
            e = tok([ask + texts[i] for i in o[a:a + 32]], padding=True, truncation=True, max_length=320, return_tensors="pt")
            out[o[a:a + 32]] = torch.nn.functional.normalize(net(**e).last_hidden_state[:, -1], dim=-1).numpy()
    return out


for share in (0.3, 0.8):
    texts, truth = fake_test(1, share); say(f"{len(texts)} passages, {len(set(truth))} prompts"); W = R.topic_vectors(texts); w = np.asarray((W @ W.T).todense()); say("topic words ready")
    E = embed(texts); e = E @ E.T; say("embeddings ready"); z = lambda s: (s - s.mean()) / s.std()
    for name, s, grid in (("topic words", w, (0.1, 0.15, 0.2, 0.25, 0.3)), ("embeddings", e, (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)), ("both", z(w) + z(e), (6, 8, 10, 12, 15, 18))):
        for t in grid: print(f"share of pairs {share}, {name}, threshold {t}:", R.quality(R.link(s, t), truth), flush=True)
say("done"); run.finish()

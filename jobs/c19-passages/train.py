"""Draws the passages for jobs/c19-surprise, where small language models say how surprising every word is.

All passages of the competition, newer public passages, and a sample of the public pool with every author equally often. The pool is
too large for the small machine that does the reading, so this first step runs on a free Kaggle CPU.
"""
import os
import numpy as np
import pandas as pd

import groups as G
import resumable
import validate as V

run, EACH, MORE = resumable.Run(), 3000, 2000  # pool passages per author in the first and in the second round
ids, text, y, _ = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); out = [pd.DataFrame({"part": "competition", "id": ids, "text": text, "y": y})]
q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str}); out.append(pd.DataFrame({"part": "outside_passages", "id": q["id"], "text": q["text"], "y": q["model"].map(V.LABELS.index)}))
pool, rng = G.Pool(hold_rows=4000), np.random.default_rng(19); row = lambda part, i: pd.DataFrame({"part": part, "id": [str(k) for k in i], "text": pool.text[i], "y": pool.y[i]}); first, later = [], []
for c in range(len(V.LABELS)):
    i = np.flatnonzero((pool.y == c) & pool.free); i = rng.choice(i, min(EACH + MORE, len(i)), replace=False, p=pool.w[i] / pool.w[i].sum()); first.append(i[:EACH]); later.append(i[EACH:])
out += [row("set aside", np.flatnonzero(~pool.free)), row("pool", rng.permutation(np.concatenate(first))), row("pool, more", rng.permutation(np.concatenate(later)))]
d = pd.concat(out, ignore_index=True); d.to_json(os.path.join(run.dir, "passages.jsonl.gz"), orient="records", lines=True, force_ascii=False)
print(d.groupby("part", sort=False).size().to_dict()); print(d.groupby(["part", "y"]).size().unstack(fill_value=0).to_string()); print("empty:", int(d["text"].isna().sum()), "| drawn twice:", int(d[d["part"].str.startswith("pool")]["id"].duplicated().sum())); run.finish()

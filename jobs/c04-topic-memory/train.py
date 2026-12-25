"""Do readers do better on topics they met in training? A natural experiment on finished models.

The public system was trained on pool texts about our training topics, my encoders were not. For one prompt the pool
holds many same-topic texts by some authors and none by others. If remembered topics matter, the public system's hit
rate should rise with the number of same-topic texts by the same author, and my encoders' should not.
"""
import os
import numpy as np
import pandas as pd

import groups as G
import resumable
import stack
import validate as V

run = resumable.Run(); root = resumable.data("name-that-llm"); csv = os.path.join(root, "train.csv"); _, text, y, prompts = V.load(csv); N, C = len(y), len(V.LABELS)
p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "model", "n_words"]); o = pd.read_parquet(G.find("overlap.parquet")); assert (o["id"].to_numpy() == p["id"].to_numpy()).all()
use = p["n_words"].between(30, 300).to_numpy() & p["model"].isin(V.LABELS).to_numpy(); names = np.array(sorted(set(prompts))); row = np.searchsorted(names, prompts)
S = stack.Public(G.find("e11b_oof_rows.csv"), csv); seen = np.bincount(S.row, minlength=N)
smooth = lambda a: np.clip(a - np.logaddexp.reduce(a, 1, keepdims=True), np.log(1e-3), None)
right = lambda lp: (lp.argmax(1) == y).astype(float); conf = lambda lp: smooth(lp)[np.arange(N), y]
pub_hit = np.bincount(S.row, (S.lp.argmax(1) == S.t).astype(float), N) / np.maximum(seen, 1); pub_conf = np.bincount(S.row, smooth(S.lp)[np.arange(len(S.row)), S.t], N) / np.maximum(seen, 1)
z = np.load(G.find("e11b_component_oofs_2699.npz"), allow_pickle=True); ids = V.load(csv)[0]; at = {i: k for k, i in enumerate(z["ids"])}; nat = np.log(np.clip(z["native_q8_plain"][[at[i] for i in ids]], 1e-9, None)) if z["native_q8_plain"].min() >= 0 else z["native_q8_plain"][[at[i] for i in ids]]
import glob
mine = {}
for f in glob.glob("/kaggle/input/**/*.npy", recursive=True):
    if "/oof/" in f and not f.endswith("_stage1.npy"): mine[f.split("/oof/")[0].split("/")[-2] + "/" + os.path.basename(f)] = np.load(f)
print("my models:", {k: round(V.bacc(y, v.argmax(1)), 4) for k, v in mine.items()}); own = sum(smooth(v) for v in mine.values()) / len(mine)
print("rows seen in the public draws:", int((seen > 0).sum()), "| public", round(float(np.mean([pub_hit[(y == c) & (seen > 0)].mean() for c in range(C)])), 4), "| one public reader", round(V.bacc(y, nat.argmax(1)), 4), "| mine", round(V.bacc(y, own.argmax(1)), 4))
out = {"public system": (pub_hit, pub_conf), "one public reader (8B)": (right(nat), conf(nat)), "my encoders": (right(own), conf(own))}

for thr in (0.2, 0.3):
    k = use & (o["sim"].to_numpy() >= thr); t, m = np.searchsorted(names, o["train_prompt"].to_numpy()[k]), p["model"].to_numpy()[k]; m = np.array([V.LABELS.index(a) for a in m])
    n = np.zeros((len(names), C)); np.add.at(n, (t, m), 1); same = n[row, y]; fam = np.array([n[row[i], (V.FAMILY == V.FAMILY[y[i]])].sum() for i in range(N)]) - same
    print(f"\n== similarity {thr}: {int(k.sum())} pool rows; same-topic texts by the same author per training passage: median {np.median(same):.0f}, mean {same.mean():.1f}, none for {np.mean(same == 0):.2f}")
    a, b = np.log2(1 + same), np.log2(1 + fam); X = np.hstack([a[:, None], b[:, None], np.eye(len(names))[row], np.eye(C)[y]])
    for what, j in (("hit rate", 0), ("log-probability of the truth", 1)):
        for name, v in {**{q: r[j] for q, r in out.items()}, "public minus mine": out["public system"][j] - out["my encoders"][j]}.items():
            ok = seen > 0; beta = np.linalg.lstsq(X[ok], v[ok], rcond=None)[0][:2]; rng, boot = np.random.default_rng(0), []; where = [np.flatnonzero((row == g) & ok) for g in range(len(names))]
            for _ in range(200):
                g = rng.integers(0, len(names), len(names)); i = np.concatenate([where[q] for q in g]); D = np.hstack([a[i, None], b[i, None], np.eye(len(names))[np.repeat(np.arange(len(g)), [len(where[q]) for q in g])], np.eye(C)[y[i]]]); boot.append(np.linalg.lstsq(D, v[i], rcond=None)[0][:2])
            lo, hi = np.percentile(boot, [5, 95], 0); print(f"{what:29s} {name:24s} per doubling of same-author texts {beta[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}] | of texts by its siblings {beta[1]:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}] | worth in total {beta[0] * a[ok].mean() + beta[1] * b[ok].mean():+.3f}", flush=True)
    q = np.digitize(same, [1, 4, 16]); print("hit rate by number of same-author same-topic texts:"); print(pd.DataFrame({"texts": np.array(["0", "1-3", "4-15", "16+"])[q], "rows": 1, **{k: r[0] for k, r in out.items()}})[seen > 0].groupby("texts").agg({"rows": "sum", **{k: "mean" for k in out}}).round(3).to_string())
run.finish()

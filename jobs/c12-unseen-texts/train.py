"""What do my models add to four large public readers on texts that none of them has seen?

aryanawasthiteykik published what the four large cluster readers of the best public notebooks say about 6,486 passages
that are newer than those readers (kirderf's generated passages). There they are right for 0.777 of the passages, close
to their leaderboard score, while the usual offline tests promise 0.81. So this is a second, more honest judge.

Only 12 of the 18 models occur in these passages. As their author showed, a mix can then look better just by naming the
six others less often. Here the choice is therefore always among the 12.
"""
import os, time
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

import groups as G
import predict
import resumable
import stack
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str, "prompt_id": str}); y, prompts, group, text, N = q["model"].map(V.LABELS.index).to_numpy(), q["prompt_id"].to_numpy(), pd.factorize(q["read_together"])[0], q["text"].tolist(), len(q)
r = pd.read_csv(G.find("reader_log_probs.csv"), dtype={"id": str}); norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True); large = {n: norm(d.set_index("id").loc[q["id"], V.LABELS].to_numpy(float)) for n, d in r.groupby("reader")}; four = norm(np.mean([large[n] for n in sorted(large)], 0))
size = np.bincount(group)[group]; say(N, "passages for", len(set(prompts)), "prompts, read together in groups of", dict(zip(*np.unique(np.bincount(group), return_counts=True))))

# which of them my readers have met: the passage itself, or its prompt
plain = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip(); p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["text", "prompt_canon"])
met = plain(q["text"]).str[:60].isin(set(plain(p["text"]).str[:60])).to_numpy(); asked = plain(q["prompt"]).str[:80].isin(set(plain(p["prompt_canon"].dropna().astype(str)).str[:80])).to_numpy(); new = ~met; say("in the public pool, so perhaps known to my readers:", int(met.sum()), "passages; prompts of the others that are in the pool:", int((asked & new).sum()), "of", int(new.sum()))

FOLDER = os.environ.get("NTL_FOLDER"); order = np.argsort(group, kind="stable"); parts = np.split(order, np.flatnonzero(np.diff(group[order])) + 1)
WAYS = {"alone": [np.array([i]) for i in range(N)], **{f"group, order {k + 1}": [np.roll(s, -k) for s in parts if k < len(s) or k == 0] for k in range(4)}}  # every passage is once first, second, third and fourth
for name, weights, ways in (("r01 stage 1", "stage1.pt", list(WAYS)), ("r01 final", "final.pt", list(WAYS)[:2])):
    if run.is_done(name): continue
    FOLDER = FOLDER or snapshot_download("Qwen/Qwen3-4B-Base", allow_patterns=["*.json", "*.safetensors", "*.txt"]); todo = [(w, s) for w in ways for s in WAYS[w]]; rows, g = np.concatenate([s for _, s in todo]), np.repeat(np.arange(len(todo)), [len(s) for _, s in todo])
    out, t = predict.read(FOLDER, G.find(weights), [text[i] for i in rows], g, kinds=("group",))["group"], time.time(); way = np.repeat([ways.index(w) for w, _ in todo], [len(s) for _, s in todo]); mine = {}
    for k, w in enumerate(ways): mine[w] = np.full((N, len(V.LABELS)), np.nan, np.float32); mine[w][rows[way == k]] = out[way == k]
    np.savez_compressed(os.path.join(run.dir, name + ".npz"), **mine); run.mark_done(name); say(name, "has read", len(rows), "passages")
np.savez_compressed(os.path.join(run.dir, "rows.npz"), id=q["id"].to_numpy(str), y=y, met=met, asked=asked, group=group)

def gain(a, b, r):
    """Change in recall, averaged over the models that occur, and its 90% range when whole prompts are drawn again."""
    k = np.unique(prompts[r], return_inverse=True)[1]; n, d = np.zeros((k.max() + 1, len(V.LABELS))), np.zeros((k.max() + 1, len(V.LABELS))); np.add.at(n, (k, y[r]), 1); np.add.at(d, (k, y[r]), (a[r].argmax(1) == y[r]) * 1.0 - (b[r].argmax(1) == y[r]))
    w = np.random.default_rng(V.SEED).multinomial(len(n), np.ones(len(n)) / len(n), 1000); boot = ((w @ d)[:, here] / np.maximum((w @ n)[:, here], 1e-9)).mean(1); lo, hi = np.percentile(boot, [5, 95]); return f"{(d.sum(0)[here] / n.sum(0)[here]).mean():+.4f} ({lo:+.4f} to {hi:+.4f})"


here = np.isin(np.arange(len(V.LABELS)), y); among = lambda z: np.where(here, z, -np.inf); score = lambda z, r: V.bacc(y[r], among(z)[r].argmax(1)); z = {n: dict(np.load(os.path.join(run.dir, n + ".npz"))) for n in ("r01 stage 1", "r01 final")}
z = {n: {w: norm(a.astype(float)) for w, a in d.items()} for n, d in z.items()}; s1, full = z["r01 stage 1"], z["r01 final"]; first = s1["group, order 1"]; turned = np.nanmean([s1[w] for w in WAYS if w != "alone"], 0)  # a group of two has only two orders
mine = {"stage 1, alone": s1["alone"], "stage 1, in groups": first, "stage 1, in groups, four orders averaged": norm(turned), "final, alone": full["alone"], "final, in groups": full["group, order 1"], "both, in groups": norm((first + full["group, order 1"]) / 2)}
for what, r in (("passages that are not in the pool", new), ("passages in the pool", met)):
    if r.sum() < 300: continue
    print(f"\n== {what}: {r.sum()}, choice among the {here.sum()} models that occur\nfour large readers, equal weights: {score(four, r):.4f}; each alone:", {n: round(score(a, r), 4) for n, a in large.items()})
    for name, a in mine.items():
        print(f"{name}: right for {score(a, r):.4f}, when the company is known {V.bacc(y[r], np.where(V.FAMILY[None] == V.FAMILY[y][:, None], among(a), -np.inf)[r].argmax(1)):.4f}")
        for share, weight in ((0.1, 0), (0.15, 0.2), (0.25, 0.2), (0.35, 0.2)): m = stack.mixed(four, a, share, weight); print(f"   share {share}, weight {weight} inside companies: {score(m, r):.4f}", gain(among(m), among(four), r), flush=True)
    print("four orders against one:", gain(among(mine["stage 1, in groups, four orders averaged"]), among(first), r))
run.finish()

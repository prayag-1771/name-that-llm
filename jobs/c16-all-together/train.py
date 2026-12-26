"""What does each of my models still add when the others are there? The public pair reader, my 4B reader and my 4B imitator, one on top of the other.

Two judges:
1. the published out-of-fold predictions of a strong public system on 60 test-like draws of the training passages. Every model here is out of fold too;
2. 6,486 newer public passages that the four large public readers have never seen (see jobs/c12-unseen-texts).
Only the imitator has to read something here. The others have done their reading in earlier jobs.
"""
import os, time
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

import groups as G
import pairs as P
import predict
import resumable
import stack
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n); C, norm = len(V.LABELS), lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True); mean = lambda *z: norm(np.mean([norm(np.asarray(a, float)) for a in z], 0))
IMITATOR = os.environ.get("NTL_IMITATOR", "ntl-g03-imitator-qwen3-4b"); q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str, "prompt_id": str})
for w in ("stage1", "final"):
    if run.is_done(w): continue
    folder = os.environ.get("NTL_FOLDER") or snapshot_download("Qwen/Qwen3-4B-Base", allow_patterns=["*.json", "*.safetensors", "*.txt"]); t = time.time(); z = predict.imitate(folder, G.find(f"{IMITATOR}/**/{w}.pt"), G.find(f"{IMITATOR}/**/words.npz"), q["text"].tolist())
    np.savez_compressed(path(f"imitator-{w}.npz"), id=q["id"].to_numpy(str), alone=z["alone"], words=z["words"].astype(np.float16), start=z["start"]); say("the imitator,", w, "has read", len(q), "passages in", round(time.time() - t), "s"); run.mark_done(w)


def boot(prompts, y, a, b, here=np.ones(C, bool)):
    """Change in recall, averaged over the models that occur, and its 90% range when whole prompts are drawn again."""
    k = np.unique(prompts, return_inverse=True)[1]; n, d = np.zeros((k.max() + 1, C)), np.zeros((k.max() + 1, C)); np.add.at(n, (k, y), 1); np.add.at(d, (k, y), (a.argmax(1) == y) * 1.0 - (b.argmax(1) == y))
    w = np.random.default_rng(V.SEED).multinomial(len(n), np.ones(len(n)) / len(n), 1000); s = ((w @ d)[:, here] / np.maximum((w @ n)[:, here], 1e-9)).mean(1); lo, hi = np.percentile(s, [5, 95]); return f"{(d.sum(0)[here] / n.sum(0)[here]).mean():+.4f} ({lo:+.4f} to {hi:+.4f})"


def ladder(title, base, pair, mine, imitators, score, gain, rule):
    """Every model on top of the ones before it."""
    print(f"\n== {title}: {score(base):.4f}", flush=True)
    for ps in (0, .3, .45):
        b = stack.mixed(base, pair, ps) if ps else base; print(f"pair reader at {ps}: {score(b):.4f}", gain(b, base) if ps else "")
        for s, w in ((0, 0), (.1, .1), (.15, .2)):
            r = stack.mixed(b, mine, s, w) if s else b
            if s: print(f"   + my reader at {s} and {w} inside companies: {score(r):.4f}", gain(r, b))
            for name, i in imitators.items():
                if name != "both" and (ps, s) != (.45, .15): continue
                best = {v: stack.mixed(r, i, 0, v) for v in (.1, .2, .3, .4, .6)}; v = max(best, key=lambda k: score(best[k])); print(f"      + imitator {name}, inside companies: " + ", ".join(f"{k}: {score(m):.4f}" for k, m in best.items()), "| best", gain(best[v], r), flush=True)
            if s == .15: m = stack.mixed(r, imitators["both"], 0, .3); u = rule(m); print(f"      + different authors for one prompt, after the imitator at 0.3: {score(m):.4f} -> {score(u):.4f}", gain(u, m), flush=True)


# 1. the strong public system
csv = os.path.join(resumable.data("name-that-llm"), "train.csv"); S = stack.Public(G.find("e11b_oof_rows.csv"), csv); z = np.load(G.find("ntl-c13-pair-reader/**/train.npz")); alone, two = norm(z["alone"].astype(float)), norm(z["partner"].astype(float)); pair = np.where((S.size == 1)[:, None], alone[S.row], two[S.row])
mine = S.expand({k: mean(*[np.load(G.find(f"ntl-r01-reader-qwen3-4b/**/qwen3-4b-base_{s}_k{k}.npy")) for s in ("stage1", "both")]) for k in (1, 2, 4)}); own = {s: norm(np.load(G.find(f"{IMITATOR}/**/qwen3-4b-base-imitator_{s}.npy")).astype(float))[S.row] for s in ("stage1", "both")}; own = {"before fine-tuning": own["stage1"], "after": own["both"], "both": mean(own["stage1"], own["both"])}
rows = pd.read_csv(G.find("e11b_oof_rows.csv"), usecols=["cluster_id"], dtype=str)["cluster_id"].to_numpy(str); g = np.unique(np.char.add(np.char.add(S.draw.astype(str), "|"), rows), return_inverse=True)[1]; order = np.argsort(g, kind="stable"); near = [np.stack([order[:-k], order[k:]], 1)[g[order[:-k]] == g[order[k:]]] for k in range(1, 6)]; near = np.concatenate(near)
ladder("published strong system", S.lp, pair, mine, own, S.score, lambda a, b: S.compare(a, b, 1000), lambda m: P.distinct(m, near, np.full(len(near), .95)))

# 2. newer passages
y, prompts = q["model"].map(V.LABELS.index).to_numpy(), q["prompt_id"].to_numpy(); r = pd.read_csv(G.find("reader_log_probs.csv"), dtype={"id": str}); four = mean(*[d.set_index("id").loc[q["id"], V.LABELS].to_numpy(float) for _, d in r.groupby("reader")]); met = np.load(G.find("ntl-c12-unseen-texts/**/rows.npz"))["met"]; new = ~met; here = np.isin(np.arange(C), y); among = lambda a: np.where(here, a, -np.inf)
pair = norm(np.load(G.find("ntl-c13-pair-reader/**/unseen.npz"))["partner"].astype(float)); w = {n: np.load(G.find(f"ntl-c12-unseen-texts/**/r01 {n}.npz"))["group, order 1"] for n in ("stage 1", "final")}; mine = mean(w["stage 1"], w["final"]); own = {s: np.load(path(f"imitator-{s}.npz"))["alone"] for s in ("stage1", "final")}; own = {"before fine-tuning": norm(own["stage1"].astype(float)), "after": norm(own["final"].astype(float)), "both": mean(own["stage1"], own["final"])}
k = pd.factorize(q["read_together"])[0]; order = np.argsort(k, kind="stable"); near = np.concatenate([np.stack([order[:-d], order[d:]], 1)[k[order[:-d]] == k[order[d:]]] for d in range(1, 6)])
for what, i in (("newer passages that are not in the public pool", new), ("newer passages in the pool", met)):
    if i.sum() < 300: continue
    ladder(f"four large readers, {what} ({i.sum()}), choice among {here.sum()} models", four, pair, mine, own, lambda a: V.bacc(y[i], among(a)[i].argmax(1)), lambda a, b: boot(prompts[i], y[i], among(a)[i], among(b)[i], here), lambda m: P.distinct(m, near, np.full(len(near), .95)))
run.finish()

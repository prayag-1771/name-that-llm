"""Is my 4B reader better after a second training session? The honest judge: newer public passages that the four large public readers have never seen.

On the competition's own passages the second session (jobs/r08-reader-qwen3-4b-more) added nothing that is proven. Here both versions read the same
6,486 newer passages in the same groups. Only those that are not in the public pool count, because my readers learned from the pool.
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

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True); mean = lambda *z: norm(np.mean([norm(np.asarray(a, float)) for a in z], 0))
q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str, "prompt_id": str}); y, prompts, group, N = q["model"].map(V.LABELS.index).to_numpy(), q["prompt_id"].to_numpy(), pd.factorize(q["read_together"])[0], len(q)
r = pd.read_csv(G.find("reader_log_probs.csv"), dtype={"id": str}); weight = {"phi4": .14982, "q14": .12258, "mistral": .2987, "gemma": .2652}; large = {n: norm(d.set_index("id").loc[q["id"], V.LABELS].to_numpy(float)) for n, d in r.groupby("reader") if n in weight}; assert set(weight) == set(large), sorted(large); four = norm(sum(w * large[n] for n, w in weight.items()) / sum(weight.values()))
old = np.load(G.find("ntl-c12-unseen-texts/**/rows.npz")); assert old["id"].tolist() == q["id"].tolist(); new = ~old["met"]; say(N, "passages,", int(new.sum()), "of them not in the pool; large readers:", sorted(large))

for name in ("stage1", "final"):
    if run.is_done(name): continue
    folder = os.environ.get("NTL_FOLDER") or snapshot_download("Qwen/Qwen3-4B-Base", allow_patterns=["*.json", "*.safetensors", "*.txt"])
    np.save(os.path.join(run.dir, name + ".npy"), predict.read(folder, G.find(f"ntl-r08-reader-qwen3-4b-more/**/{name}.pt"), q["text"].tolist(), group, kinds=("group",))["group"]); run.mark_done(name); say("second session,", name, "has read them")

here = np.isin(np.arange(len(V.LABELS)), y); among = lambda z: np.where(here, z, -np.inf); score = lambda z, i: V.bacc(y[i], among(z)[i].argmax(1))


def gain(a, b, i):
    """Change in recall, averaged over the models that occur, and its 90% range when whole prompts are drawn again."""
    a, b, C = among(a)[i], among(b)[i], len(V.LABELS); k = np.unique(prompts[i], return_inverse=True)[1]; n, d = np.zeros((k.max() + 1, C)), np.zeros((k.max() + 1, C)); np.add.at(n, (k, y[i]), 1); np.add.at(d, (k, y[i]), (a.argmax(1) == y[i]) * 1.0 - (b.argmax(1) == y[i]))
    w = np.random.default_rng(V.SEED).multinomial(len(n), np.ones(len(n)) / len(n), 1000); s = ((w @ d)[:, here] / np.maximum((w @ n)[:, here], 1e-9)).mean(1); lo, hi = np.percentile(s, [5, 95]); return f"{(d.sum(0)[here] / n.sum(0)[here]).mean():+.4f} ({lo:+.4f} to {hi:+.4f})"


one = {k: norm(np.load(G.find(f"ntl-c12-unseen-texts/**/{f}.npz"))["group, order 1"].astype(float)) for k, f in (("before", "r01 stage 1"), ("after", "r01 final"))}; two = {k: norm(np.load(os.path.join(run.dir, f + ".npy")).astype(float)) for k, f in (("before", "stage1"), ("after", "final"))}
imitator = norm(np.load(G.find("ntl-c16-all-together/**/imitator-stage1.npz"))["alone"].astype(float)); both = lambda m, s=.2: stack.mixed(stack.mixed(four, m, s, .2), imitator, 0, .2); now = both(one["before"])
ways = {"first session, before fine-tuning (now in use)": one["before"], "second session, before": two["before"], "both sessions, before": mean(one["before"], two["before"]), "first session, after": one["after"], "second session, after": two["after"], "second session, before and after": mean(two["before"], two["after"]), "all four": mean(one["before"], two["before"], one["after"], two["after"])}
for what, i in (("newer passages that are not in the pool", new), ("newer passages in the pool, which my readers may know", ~new)):
    print(f"\n== {what}: {i.sum()}; four large readers {score(four, i):.4f}, with my first reader and my imitator {score(now, i):.4f}")
    for name, m in ways.items(): print(f"{name:48s} alone {score(m, i):.4f}   with the large readers and my imitator {score(both(m), i):.4f}, to the large readers {gain(both(m), four, i)}, to the mix in use {gain(both(m), now, i)}", flush=True)
run.finish()

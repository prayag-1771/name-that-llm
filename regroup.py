"""Finds the passages of a test that answer the same prompt. Runs inside a submission, as a program of its own so that it leaves no GPU memory behind.

    python regroup.py --query test.csv --base FOLDER --adapter adapter_model.safetensors --pairs pairs.npz --out groups.npz

1. Qwen3-Embedding-8B describes every passage, as published or with stupidxie's prompt adapter, or both: whatever pairs.npz was made with.
2. The pair model learns again from prepared pairs (jobs/c15-prompt-groups). That takes seconds and does not depend on the version of a library.
3. It judges all likely pairs of passages, and the groups are formed from its probabilities.
"""
import argparse, faulthandler, json, os, time

import numpy as np
import pandas as pd

import pairs as P
import split


def embeddings(texts, base, adapter, wanted, devs=None, tokens=8192):
    """Texts as Qwen3-Embedding-8B sees them. wanted: "plain", "adapter" or both. The adapter is merged in last, so the order is fixed."""
    t0 = time.time(); m = split.Split(base, devs=devs); seqs, out = split.closed(m.tok, texts), {}; print(f"embedding model ready after {time.time() - t0:.0f} s, {sum(map(len, seqs))} word pieces to read", flush=True)
    if "plain" in wanted: out["plain"] = m.read(seqs, split.last(seqs), tokens)
    if "adapter" in wanted:
        how = json.load(open(os.path.join(os.path.dirname(adapter), "adapter_config.json"))); rest = m.version("prompt", adapter, how["lora_alpha"] / how["r"]); assert not rest, list(rest)[:3]
        m.merge(["prompt"]); out["adapter"] = m.read(seqs, split.last(seqs), tokens)
    return out


def regroup(texts, E, made):
    """Group numbers of texts, and the probability of a common prompt for every likely pair. made: the prepared pairs and settings of jobs/c15-prompt-groups."""
    S = P.views(texts, E); names = [str(n) for n in made["names"]]; assert list(S) == names, (list(S), names)
    pairs = P.likely(S); X = P.describe(S, pairs)
    if made["form"]: X = np.concatenate([X, P.differ(P.form(texts), pairs)], 1)
    p = P.learn(made["X"], made["y"]).predict_proba(X)[:, 1]; n = len(texts); history = P.joins(P.table(p, pairs, n), float(made["cut"]), int(made["cap"]))
    return P.cut(history, n, float(made["cut"])), pairs, p


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument("--" + k, required=True) for k in ("query", "base", "adapter", "pairs", "out")]; a.add_argument("--devices", default=""); a = a.parse_args(); t0 = time.time(); faulthandler.dump_traceback_later(400, repeat=True)  # if it is slow, the log says where
    q = pd.read_csv(a.query, dtype={"id": str}); texts = q["text"].fillna("").astype(str).tolist(); made = np.load(a.pairs, allow_pickle=False); wanted = {str(n).split()[0] for n in made["names"]} & {"plain", "adapter"}
    E = embeddings(texts, a.base, a.adapter, wanted, [d for d in a.devices.split(",") if d] or None); t1 = time.time(); group, pairs, p = regroup(texts, E, made); size = np.bincount(group)
    np.savez(a.out, ids=q["id"].to_numpy(str), groups=group, pairs=pairs, p=p.astype(np.float32), seconds=time.time() - t0)
    print(f"{len(texts)} passages in {len(size)} groups, by size {np.bincount(size)[1:].tolist()}; embeddings {t1 - t0:.0f} s, groups {time.time() - t1:.0f} s", flush=True)

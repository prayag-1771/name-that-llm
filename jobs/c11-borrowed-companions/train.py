"""Can a passage borrow companions from the public pool?

My reader sees up to four answers to one prompt side by side, and that is where its value comes from: read alone it adds
nothing to the strong public system, in fours it adds the most. In the hidden test many passages have only one or two
companions, or none. Here the empty places are filled with pool passages on the same topic, by different authors.

The weights are those of the reader's first stage, which never saw competition data. The pool passages close to the
training prompts were left out of its training, so nothing here is familiar to it. Contributors wrote for the training
prompts, but nobody could write for the hidden ones. The honest number is therefore the one with companions from sources
that never aimed at the training prompts.
"""
import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer

import groups as G
import predict
import resumable
import stack
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C, FULL, csv = len(V.LABELS), 4, os.path.join(resumable.data("name-that-llm"), "train.csv"); _, text, y, prompts = V.load(csv); N, norm = len(y), lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)
S = stack.Public(G.find("e11b_oof_rows.csv"), csv)

p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "prompt_canon", "source_dataset"]); near = pd.read_parquet(G.find("overlap.parquet")); assert (near["id"].to_numpy() == p["id"].to_numpy()).all()
p["sim"] = near["sim"].to_numpy(); p = p[p["n_words"].between(30, 300) & p["model"].isin(V.LABELS) & ~p["text"].isin(set(text))].reset_index(drop=True); label, pool = p["model"].map(V.LABELS.index).to_numpy(), p["text"].to_numpy()
asked = p.groupby("prompt_canon").agg(sim=("sim", "mean"), source=("source_dataset", "first")); aimed = asked.groupby("source")["sim"].agg(lambda s: (s >= 0.2).mean()); blind = p["source_dataset"].isin(aimed[aimed < 0.02].index).to_numpy()
tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=3, sublinear_tf=True, dtype=np.float32); P = tv.fit_transform(p["text"]); T = tv.transform(text); say(len(p), "pool passages,", int(blind.sum()), "from sources that aimed elsewhere")
# The company the public system believes in. Answers in one group always have different authors, so companions should come from the other companies.
belief = np.zeros((N, 6)); np.add.at(belief, S.row, np.stack([np.exp(S.lp[:, V.FAMILY == f]).sum(1) for f in range(6)], 1)); company = belief.argmax(1); print("the public system's company is right for", round(float((company == V.FAMILY[y]).mean()), 4), "of the passages")


def neighbours(groups, rows, most=80):
    """For every group of competition passages the closest of these pool passages, best first, and how close they are."""
    M = P[rows]

    def some(a):
        q = np.stack([np.asarray(T[s].mean(0)).ravel() for s in groups[a:a + 60]]); q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        s = np.asarray(M @ q.T.astype(np.float32)).T; o = np.argpartition(-s, most, 1)[:, :most]; v = np.take_along_axis(s, o, 1); k = np.argsort(-v, 1); return rows[np.take_along_axis(o, k, 1)], np.take_along_axis(v, k, 1)
    r = list(ThreadPoolExecutor(4).map(some, range(0, len(groups), 60))); return np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])


def fill(groups, found, others=True):
    """Borrows companions until every group has FULL answers: the closest first, all by different authors. others: only by companies that the group does not hold yet."""
    out, how = [], []
    for s, rows, sims in zip(groups, *found):
        used, held, take = set(), set(company[s]) if others else set(), []
        for r, v in zip(rows, sims):
            if len(take) == FULL - len(s): break
            if label[r] not in used and V.FAMILY[label[r]] not in held: used.add(label[r]); take.append(int(r)); how.append(v)
        out.append(take)
    return groups, out, float(np.mean(how))


alone, pairs, everywhere, elsewhere = [np.array([i]) for i in range(N)], G.split_all(np.arange(N), y, prompts, 5, 2), np.arange(len(p)), np.flatnonzero(blind); rng = np.random.default_rng(0); other = [np.array([rng.choice(np.flatnonzero(prompts != prompts[i]))]) for i in range(N)]
near_all, near_blind, near_other, near_pair = neighbours(alone, everywhere), neighbours(alone, elsewhere), neighbours(other, elsewhere), neighbours(pairs, elsewhere); say("companions found")
PLANS = {"single, 3 borrowed": fill(alone, near_blind), "single, 3 borrowed from any company": fill(alone, near_blind, False), "single, 3 borrowed, sources that aimed at the prompts too": fill(alone, near_all),
         "single, 3 borrowed on another topic": fill(alone, near_other), "pair, 2 borrowed": fill(pairs, near_pair)}

texts, group, at = [], [], {}
for name, (mine, borrowed, sim) in PLANS.items():
    at[name] = np.full(N, -1)
    for s, extra in zip(mine, borrowed): at[name][s] = len(texts) + np.arange(len(s)); group += [group[-1] + 1 if group else 0] * (len(s) + len(extra)); texts += [text[i] for i in s] + [pool[r] for r in extra]
    print(f"{name}: companions share {sim:.2f} of the topic, {np.mean([len(e) for e in borrowed]):.2f} per group; same author as a passage of the group in {np.mean([bool(set(label[e]) & set(y[s])) for s, e in zip(mine, borrowed)]):.3f} of the groups")
if not run.is_done("read"):
    folder, weights = os.environ.get("NTL_FOLDER") or snapshot_download("Qwen/Qwen3-4B-Base", allow_patterns=["*.json", "*.safetensors", "*.txt"]), G.find("stage1.pt"); say("reading", len(texts), "passages with", weights)
    mix = np.random.default_rng(1).permutation(len(texts)); r = predict.read(folder, weights, [texts[i] for i in mix], np.array(group)[mix], kinds=("group",))["group"]; back = np.empty_like(r); back[mix] = r  # answers in mixed order, as in training
    np.save(os.path.join(run.dir, "read.npy"), back); run.mark_done("read"); say("read")
r = np.load(os.path.join(run.dir, "read.npy")).astype(float); got = {name: r[at[name]] for name in PLANS}; old = {k: norm(np.load(G.find(f"qwen3-4b-base_stage1_k{k}.npy")).astype(float)) for k in (1, 2, 4)}

alike = lambda x: f"right for {V.bacc(y, x.argmax(1)):.4f}, when the company is known {V.bacc(y, np.where(V.FAMILY[None] == V.FAMILY[y][:, None], x, -np.inf).argmax(1)):.4f}"
print(f"\npublic system {S.score(S.lp):.4f}\nsingle, nothing borrowed: {alike(old[1])}\ntrue pairs: {alike(old[2])}\ntrue fours: {alike(old[4])}")
for name, (mine, _, _) in PLANS.items(): print(f"{name}: {alike(got[name])}; against nothing borrowed", V.compare(y, got[name], old[2 if mine is pairs else 1], prompts))


def by_size(a, b, c):
    """My reader's opinion for every row of the public draws, by the size of the guessed group. Groups of three or more are read in true fours."""
    return np.where((S.size == 1)[:, None], a[S.row], np.where((S.size == 2)[:, None], b[S.row], c[S.row]))


single, pair = got["single, 3 borrowed"], got["pair, 2 borrowed"]; now = by_size(old[1], old[2], old[4]); ways = {
    "as now: single, pairs, fours": now, "borrowed for single passages": by_size(single, old[2], old[4]), "borrowed for single passages and pairs": by_size(single, pair, old[4]), "average of borrowed and as now": norm((by_size(single, pair, old[4]) + now) / 2),
    "the same, sources that aimed at the prompts too": by_size(got["single, 3 borrowed, sources that aimed at the prompts too"], pair, old[4]), "limit: true fours for everybody": old[4][S.row], "borrowed for everybody": single[S.row], "nothing borrowed, everybody single": old[1][S.row]}
for share, weight in ((0.15, 0.2), (0.1, 0.3), (0, 0.4)):
    print(f"\nadded to the public system with share {share} over all models and weight {weight} inside companies"); usual = stack.mixed(S.lp, now, share, weight)
    for name, x in ways.items(): mix = stack.mixed(S.lp, x, share, weight); print(f"{name:50s} {S.score(mix):.4f}", S.compare(mix, S.lp, 500), "| against now", S.compare(mix, usual, 500), flush=True)
run.finish()

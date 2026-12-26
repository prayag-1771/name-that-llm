"""Does the public pair reader help a strong system, and does my own reader still help next to it?

generalsubhra's Qwen3-14B pair reader sees a passage behind one other answer to the same prompt. Some public notebooks
give it 40 to 45% of the vote, and siemmebrahtu measured a small loss with it on new passages. It was never part of the
system whose offline predictions I use as a judge. Here it reads

1. the competition's passages, each with the one of its five versions that never saw the prompt, so that the judge can
   weigh it;
2. the 6,486 newer public passages of jobs/c12-unseen-texts, with the five versions averaged, as in a submission.

Its author does not say which prompts belong to which fold. That is found out first: a version is less sure about
prompts it has not seen.
"""
import json, os, time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import groups as G
import resumable
import split
import stack
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); path = lambda n: os.path.join(run.dir, n)
env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d)); MODEL, KEEP, TOKENS = env("MODEL", "Qwen/Qwen3-14B-Base"), env("KEEP", 28), env("TOKENS", 6144); devs = [d for d in env("DEVICES", "").split(",") if d] or None; C, norm = len(V.LABELS), lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)
csv = os.path.join(resumable.data("name-that-llm"), "train.csv"); _, text, y, prompts = V.load(csv); N, fold = len(y), V.folds(prompts); q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str}); group = pd.factorize(q["read_together"])[0]
m, heads = None, []


def ready():
    """The first 28 layers on two GPUs, and the five versions."""
    global m, SEP, ids, q_ids
    if m is None:
        m = split.Split(MODEL, KEEP, devs); SEP = m.tok.convert_tokens_to_ids("<|im_start|>"); ids, q_ids = m.tok(list(text))["input_ids"], m.tok(q["text"].tolist())["input_ids"]
        for k in range(5): f = G.find(f"fold{k}/adapter_model.safetensors"); how = json.load(open(os.path.join(os.path.dirname(f), "adapter_config.json"))); heads.append(m.version(k, f, how["lora_alpha"] / how["r"])["base_model.model.score.weight"])
        say("model ready")


def behind(ids, partner):
    """Word pieces of every passage behind its partner (-1: none), cut as its author did, and how many belong to the partner."""
    first = [ids[j][:256] + [SEP] if j >= 0 else [] for j in partner]; return [p + ids[i][:512] for i, p in enumerate(first)], [len(p) for p in first]


def by_version(seqs, skip, rows, k):
    m.use(k); s = [seqs[i] for i in rows]; return m.read(s, split.head(s, [skip[i] for i in rows], heads[k]), TOKENS)


if not run.is_done("folds"):  # four passages of every prompt, read alone by all five versions
    ready(); some = np.concatenate([np.random.default_rng(0).permutation(np.flatnonzero(prompts == p))[:4] for p in np.unique(prompts)]); seqs, skip = behind(ids, np.full(N, -1)); sure = np.array([by_version(seqs, skip, some, k)[np.arange(len(some)), y[some]] for k in range(5)])
    np.savez(path("folds.npz"), some=some, sure=sure); say("log-probability of the right answer, by version:", sure.mean(1).round(3).tolist()); run.mark_done("folds")
z = np.load(path("folds.npz")); names = np.unique(prompts); per = np.stack([[s[prompts[z["some"]] == p].mean() for p in names] for s in z["sure"]], 1); unseen, gap, first = per.argmin(1), np.sort(per, 1)[:, 1] - per.min(1), np.array([np.flatnonzero(prompts == p)[0] for p in names]); usual = np.empty(N, int)
for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(N), y, prompts)): usual[te] = k
same = float((unseen == usual[first]).mean()); say("prompts per fold, as found:", np.bincount(unseen, minlength=5).tolist(), "| how much surer the next version is: median", round(float(np.median(gap)), 3), "smallest", np.sort(gap)[:5].round(3).tolist(), "| same as GroupKFold(5):", round(same, 3), "| as my folds:", round(float((unseen == fold[first]).mean()), 3))
held = usual if same > 0.85 else unseen[np.searchsorted(names, prompts)]  # a known split that explains nearly all prompts explains the rest too

if not run.is_done("train"):
    ready(); partners, out = {"alone": np.full(N, -1), "partner": np.full(N, -1), "another partner": np.full(N, -1)}, {}
    for name, seed in (("partner", 5), ("another partner", 6)):
        for s in G.split_all(np.arange(N), y, prompts, seed, 2):
            if len(s) > 1: partners[name][s] = np.roll(s, 1)
    for name, partner in partners.items():
        seqs, skip = behind(ids, partner); out[name] = np.full((N, C), np.nan, np.float32)
        for k in range(5): rows = np.flatnonzero(held == k); out[name][rows] = by_version(seqs, skip, rows, k)
        say(name, V.report(y, out[name], prompts, fold))
    np.savez_compressed(path("train.npz"), held=held, **out); run.mark_done("train")
if not run.is_done("unseen"):
    ready(); m.merge(list(range(5))); partner = np.full(len(q), -1)
    for g in range(group.max() + 1):  # as in the public notebook: the first other answer of the group
        rows = np.flatnonzero(group == g)
        if len(rows) > 1: partner[rows] = rows[0]; partner[rows[0]] = rows[1]
    seqs, skip = behind(q_ids, partner); np.savez_compressed(path("unseen.npz"), id=q["id"].to_numpy(str), partner=m.read(seqs, split.head(seqs, skip, sum(h.float() for h in heads) / 5), TOKENS)); say("the newer passages are read"); run.mark_done("unseen")

# 1. the published system, for which every prediction is out of fold
z = np.load(path("train.npz")); z = {k: norm(z[k].astype(float)) for k in ("alone", "partner", "another partner")}; S = stack.Public(G.find("e11b_oof_rows.csv"), csv); two = norm((z["partner"] + z["another partner"]) / 2); by = lambda x: np.where((S.size == 1)[:, None], z["alone"][S.row], x[S.row])
own = {k: norm(np.mean([norm(np.load(G.find(f"qwen3-4b-base_{s}_k{k}.npy")).astype(float)) for s in ("stage1", "both")], 0)) for k in (1, 2, 4)}; r01 = S.expand(own); print(f"\npublic system {S.score(S.lp):.4f}; pair reader with two partners averaged, alone: {V.bacc(y, two.argmax(1)):.4f}")
for name, x in (("one partner", by(z["partner"])), ("two partners averaged", by(two))):
    for share in (0.1, 0.2, 0.3, 0.45, 0.6): mix = stack.mixed(S.lp, x, share); print(f"pair reader, {name}, share {share}: {S.score(mix):.4f}", S.compare(mix, S.lp, 500), flush=True)
for share in (0, 0.2, 0.3, 0.45):
    b = stack.mixed(S.lp, by(z["partner"]), share)
    for s, w in ((0.1, 0), (0.15, 0.2), (0.25, 0.2)): mix = stack.mixed(b, r01, s, w); print(f"my reader on top, pair reader at {share}, mine at {s} and {w}: {S.score(b):.4f} -> {S.score(mix):.4f}", S.compare(mix, b, 500), flush=True)

# 2. passages that the large readers have not seen
pair = norm(np.load(path("unseen.npz"))["partner"].astype(float)); r = pd.read_csv(G.find("reader_log_probs.csv"), dtype={"id": str}); four = norm(np.mean([norm(d.set_index("id").loc[q["id"], V.LABELS].to_numpy(float)) for _, d in r.groupby("reader")], 0)); qy = q["model"].map(V.LABELS.index).to_numpy(); here = np.isin(np.arange(C), qy)
right = lambda x: V.bacc(qy, np.where(here, x, -np.inf).argmax(1)); print(f"\nnewer passages, choice among the {here.sum()} models that occur: four large readers {right(four):.4f}, pair reader {right(pair):.4f}")
for share in (0.1, 0.2, 0.3, 0.45, 0.6): print(f"pair reader at {share}: {right(stack.mixed(four, pair, share)):.4f}", flush=True)
run.finish()

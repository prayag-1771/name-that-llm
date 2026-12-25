"""Can a reader learn from the test passages themselves?

The public system answers the unlabelled passages with probabilities. A small reader then learns from the labelled passages and
from these guesses at the same time, and reads the unlabelled passages again. Here one half of the competition prompts plays the
labelled data and the other half the test, then the other way round. The guesses come from the system's published out-of-fold
predictions, so nobody has seen the true answers.
"""
import os, time
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import gpu
import groups as G
import reader as R
import resumable
import stack as S
import validate as V

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d)); C = len(V.LABELS)
EPOCHS, SHARE, SMOKE = env("EPOCHS", 2), env("SHARE", 1.0), env("SMOKE", 0)  # weight of a guessed passage against a labelled one

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
folder = R.MODEL if os.path.isdir(R.MODEL) else snapshot_download(R.MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]); csv = os.path.join(resumable.data("name-that-llm"), "train.csv")
tok = AutoTokenizer.from_pretrained(folder); lay = G.Layout(tok); _, text, y, prompts = V.load(csv); X = G.tokenise(tok, text); names = sorted(set(prompts)); half = np.isin(prompts, np.random.default_rng(3).permutation(names)[::2])
P = S.Public(G.find("e11b_oof_rows.csv"), csv); one = np.random.default_rng(4).permutation(len(P.row)); draw = np.full(len(y), -1); draw[P.row[one]] = one  # one random draw per passage, because the real test has only one
guess = np.exp(P.lp[draw] - np.logaddexp.reduce(P.lp[draw], 1, keepdims=True)); say(f"the guesses are right for {V.bacc(y, guess.argmax(1)):.4f} of the passages, {(draw < 0).sum()} have none")
nets = [R.Reader(folder).to(d) for d in gpu.devices()]; t = gpu.Trainer(run, say, nets); sure = np.eye(C)[y] * (1 - R.SMOOTH) + R.SMOOTH / C
start = torch.load(G.find(R.START), map_location="cpu") if R.START else t.get()


def tensors(b, g):
    *a, rows = lay.arrays(X, b); return [torch.from_numpy(z).to(t.devs[g], non_blocking=True) for z in a], rows


def second_stage(known, guessed, seed):
    """known: rows with their true author. guessed: rows of which only the public system's opinion is used."""
    t.put(start); target, author, weight = np.where(np.isin(np.arange(len(y)), known)[:, None], sure, guess), np.where(np.isin(np.arange(len(y)), known), y, guess.argmax(1)), np.where(np.isin(np.arange(len(y)), guessed), SHARE, 1.0); rows = np.r_[known, guessed].astype(int)
    plan = [s for e in range(EPOCHS) for s in G.steps([G.split_all(rows, author, prompts, seed * 100 + e)], lay.length(X), R.TOKENS // 2, len(nets), np.random.default_rng([seed, e]))]

    def losses(net, step, g):
        size = sum(weight[i] for b in plan[step] for s in b for i in s)
        for b in plan[step][g::len(nets)]:
            a, rows = tensors(b, g); lp = net(*a).float().log_softmax(-1); yield -(torch.as_tensor(target[rows] * weight[rows, None], device=lp.device, dtype=lp.dtype) * lp).sum() / size
    t.fit(len(plan), losses, R.LR2)


def read(rows):
    """Log-probabilities when every passage is read alone, in pairs and in fours."""
    out = {}
    for k in (1, 2, 4):
        p = np.full((len(y), C), np.nan, np.float32); todo = [m for s in G.steps([G.split_all(rows, y, prompts, 5, k)], lay.length(X), R.TOKENS * 2, 1, np.random.default_rng(0)) for m in s]

        def work(net, g):
            with torch.no_grad():
                for b in todo[g::len(nets)]: a, r = tensors(b, g); p[r] = net(*a).float().log_softmax(-1).cpu().numpy()
        t.everywhere(work); out[k] = p[rows]
    return out


found = {w: {k: np.zeros((len(y), C), np.float32) for k in (1, 2, 4)} for w in ("labels only", "labels and guesses")}
for turn, known in enumerate((half, ~half)):
    a, b = np.flatnonzero(known), np.flatnonzero(~known)
    if SMOKE: a, b = a[:60], b[:60]
    for what, guessed in (("labels only", []), ("labels and guesses", b[draw[b] >= 0])):
        second_stage(a, np.array(guessed, int), 1 + turn); out = read(b); say(turn, what, {k: round(V.bacc(y[b], v.argmax(1)), 4) for k, v in out.items()})
        for k, v in out.items(): found[what][k][b] = v
if not SMOKE:
    for what, o in found.items():
        o["mix"] = np.mean([o[k] for k in (1, 2, 4)], 0); say(what, {k: round(V.bacc(y, v.argmax(1)), 4) for k, v in o.items()})
        for k, v in o.items(): V.save_oof(os.path.join(run.dir, "oof"), f"p01_{what.replace(' ', '-')}_{k if k == 'mix' else f'k{k}'}", v, V.report(y, v, prompts))
    for k in (1, 2, 4, "mix"): say(k, "guesses against labels only:", V.compare(y, found["labels and guesses"][k], found["labels only"][k], prompts))
    for what, o in found.items(): P.table(what, {k: o[k].astype(float) for k in (1, 2, 4)})
run.finish()

"""Encoder classifier trained in two stages.

Stage 1 learns from the public Open Pool, without any row about a topic from our training prompts.
Stage 2 fine-tunes on the competition data, once per validation fold, and once on everything.
Settings come from the environment, so every encoder is compared under the same recipe.
"""
import glob, os, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

import resumable
import validate as V

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, POOL_N, MAXLEN = env("MODEL", "answerdotai/ModernBERT-base"), env("POOL_N", 300_000), env("MAXLEN", 384)
BS1, LR1 = env("BS1", 64), env("LR1", 5e-5)
BS2, LR2, EPOCHS2 = env("BS2", 16), env("LR2", 2e-5), env("EPOCHS2", 3)
ACC = env("ACC", 1)  # split a batch into this many parts to save memory; the gradient is the same
PACE = env("PACE", 0)  # 1: choose the training length from held-out scores instead of using a fixed one
MAX_H = env("MAX_H", 3.0)  # with PACE: stage 1 has to finish within this many hours
NEAR = env("NEAR", 0.2)  # topic similarity to a training prompt above which a pool row is dropped (see e01-pool-audit)
C = len(V.LABELS)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL).float()  # some checkpoints are stored in fp16, training needs fp32
        d = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, C))

    def forward(self, ids, mask):
        with torch.autocast("cuda", dtype=torch.float16):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        return self.head((h.float() * m).sum(1) / m.sum(1))


def load_pool(rng):
    """Class-balanced sample of the pool, favouring rows the pool's authors weighted higher."""
    p = pd.read_parquet(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)[0], columns=["id", "text", "model", "w", "n_words"])
    near = pd.read_parquet(glob.glob("/kaggle/input/**/overlap.parquet", recursive=True)[0])
    assert (near["id"].to_numpy() == p["id"].to_numpy()).all(), "audit file does not match this pool version"
    keep = (near["sim"].to_numpy() < NEAR) & p["n_words"].between(30, 300).to_numpy() & p["model"].isin(V.LABELS).to_numpy()
    print(f"pool: {len(p)} rows, {int((near['sim'] >= NEAR).sum())} near a training prompt, {int(keep.sum())} usable", flush=True)
    p = p[keep]
    y, w = p["model"].map(V.LABELS.index).to_numpy(), p["w"].clip(0.05, 5).to_numpy(np.float64)
    pick, hold = [], np.array([], int)
    if PACE:  # set the pacing rows aside first, drawn like the training rows, so they are never trained on
        r = np.random.default_rng(8)
        hold = np.concatenate([r.choice(np.flatnonzero(y == c), 200, replace=False, p=w[y == c] / w[y == c].sum()) for c in range(C)])
    free = np.ones(len(y), bool); free[hold] = False
    for c in range(C):
        i = np.flatnonzero((y == c) & free); n = POOL_N // C
        pick.append(rng.choice(i, n, replace=len(i) < n, p=w[i] / w[i].sum()))
    pick = np.concatenate(pick)
    t = p["text"].to_numpy()
    return t[pick], y[pick], t[hold], y[hold]


def batches(lengths, bs, epochs, rng):
    """Shuffled batches of similar length. The same seed always gives the same order, so a run can resume."""
    out = []
    for _ in range(epochs):
        o = rng.permutation(len(lengths)); chunk = bs * 50; ep = []
        for a in range(0, len(o), chunk):
            s = o[a:a + chunk]; s = s[np.argsort(lengths[s], kind="stable")]
            ep += [s[b:b + bs] for b in range(0, len(s), bs)]
        out += [ep[j] for j in rng.permutation(len(ep))]
    return out


def main():
    run, t0 = resumable.Run(), time.time()
    say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    os.makedirs(os.path.join(run.dir, "oof"), exist_ok=True)
    tag = MODEL.split("/")[-1].lower(); path = lambda n: os.path.join(run.dir, n)
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = lambda texts: [np.array(x, np.int32) for x in tok(list(texts), truncation=True, max_length=MAXLEN)["input_ids"]]
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
    fold, X = V.folds(prompts), enc(text)
    say(MODEL, "on", torch.cuda.device_count(), torch.cuda.get_device_name(0))

    def collate(X, i):
        n = max(len(X[j]) for j in i)
        ids, mask = np.full((len(i), n), tok.pad_token_id), np.zeros((len(i), n), np.int64)
        for r, j in enumerate(i):
            ids[r, :len(X[j])], mask[r, :len(X[j])] = X[j], 1
        return torch.from_numpy(ids).long().cuda(), torch.from_numpy(mask).cuda()

    def predict(net, X, bs=128):
        net.eval(); o = np.argsort([len(x) for x in X]); out = np.zeros((len(X), C), np.float32); dp = nn.DataParallel(net)
        with torch.no_grad():
            for a in range(0, len(o), bs):
                i = o[a:a + bs]; out[i] = dp(*collate(X, i)).log_softmax(-1).cpu().numpy()
        return out

    def fit(net, X, y, bs, lr, epochs, seed, resume=False, max_steps=None, pace=None, probe=None, each_epoch=None):
        plan = batches(np.array([len(x) for x in X]), bs, epochs, np.random.default_rng(seed))[:max_steps]
        decay = [p for p in net.parameters() if p.ndim > 1]; rest = [p for p in net.parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=lr)
        warm = max(1, len(plan) // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, pace.lr if pace else lambda s: min((s + 1) / warm, max(0.0, (len(plan) - s) / max(1, len(plan) - warm))))
        scaler, dp, step, bad, avg = torch.amp.GradScaler("cuda"), nn.DataParallel(net), 0, 0, None
        if resume and (ck := run.load()):
            net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
            step = ck["step"]; say("resumed at step", step)
            if pace: pace.load(ck["pace"])
        y, t, first = torch.as_tensor(y), time.time(), step
        net.train()
        used = pace.used if pace and hasattr(pace, "used") else 0.0  # hours spent before a resume
        while step < len(plan) and not (pace and pace.done(step)):
            i = plan[step]
            loss = 0.0
            for j in np.array_split(i, min(ACC, len(i))):
                part = nn.functional.cross_entropy(dp(*collate(X, j)), y[j].cuda(), label_smoothing=0.05) * len(j) / len(i)
                scaler.scale(part).backward(); loss = loss + part.detach()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 20 == 0:
                v = loss.item(); bad = 0 if np.isfinite(v) else bad + 1
                if bad >= 5:
                    raise RuntimeError("loss is not a number")
                avg = v if avg is None or not np.isfinite(avg) else 0.9 * avg + 0.1 * v
            if pace and step % 50 == 0:
                h = (time.time() - t) / 3600; pace.used = used + h; pace.clock(step, pace.used, h / (step - first))
            if pace and probe and step % (len(plan) // 12) == 0 and step < pace.tail:
                v = probe(net); net.train(); pace.probe(step, v); say(f"held-out score at step {step}: {v:.4f}", f"-> winding down, {pace.why}" if pace.tail == step else "")
            if each_epoch and step % (len(plan) // epochs) == 0:
                each_epoch(net); net.train()
            if resume and step % 400 == 0:
                s = (time.time() - t) / (step - first); say(f"step {step}/{len(plan)} loss {avg:.3f}, {s:.2f} s/step, {(len(plan) - step) * s / 60:.0f} min left")
            if resume and (run.should_save() or run.out_of_time()):
                st = {"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "pace": pace.state() if pace else None}
                run.pause(st) if run.out_of_time() else run.save(st)
        return net

    half = lambda net: {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}

    def second_stage(train_rows, seed, epochs=None, each_epoch=None):
        epochs = epochs or EPOCHS2
        torch.manual_seed(seed); net = Net(); net.load_state_dict(torch.load(path("stage1.pt"))); net = net.float().cuda()
        return fit(net, [X[i] for i in train_rows], y[train_rows], BS2, LR2, epochs, seed, each_epoch=each_epoch)

    if not run.is_done("stage1"):
        torch.manual_seed(1); net = Net().cuda()
        longest = enc([" ".join(text[:12])] * BS1 * 3)
        fit(net, longest, y[:len(longest)], BS1, LR1, 1, 0, max_steps=3)  # rehearsal with the largest batches: find bugs now, not after an hour
        say("peak memory GB", [round(torch.cuda.max_memory_allocated(g) / 1e9, 1) for g in range(torch.cuda.device_count())])
        torch.save(half(net), path("stage1.pt")); r = second_stage(np.arange(40), 0); assert np.isfinite(predict(r, X[:64])).all()
        del net, r; torch.cuda.empty_cache(); say("rehearsal passed")
        texts, py, htexts, hy = load_pool(np.random.default_rng(7)); PX = enc(texts); say("pool tokenised, mean length", round(np.mean([len(x) for x in PX])))
        pace = probe = None
        if PACE:
            from pacing import Pace
            HX = enc(htexts); pace = Pace(len(batches(np.array([len(x) for x in PX]), BS1, 1, np.random.default_rng(11))), max_hours=MAX_H)
            probe = lambda n: V.bacc(hy, predict(n, HX).argmax(1))
        torch.manual_seed(1); net = fit(Net().cuda(), PX, py, BS1, LR1, 1, 11, resume=True, pace=pace, probe=probe)
        torch.save(half(net), path("stage1.pt"))
        p = predict(net, X); r = V.report(y, p, prompts, fold); V.save_oof(path("oof"), tag + "_stage1", p, r); say("stage 1 only:", r)
        run.mark_done("stage1"); del net; torch.cuda.empty_cache()
    epochs2 = EPOCHS2
    if PACE:  # one trial on prompts set aside from the training rows decides the epochs for every fold
        if not os.path.exists(path("epochs2.txt")):
            from pacing import choose_epochs
            inner = np.isin(prompts, sorted(set(prompts[fold != 0]))[::5]) & (fold != 0); te, scores = np.flatnonzero(inner), []
            second_stage(np.flatnonzero(~inner & (fold != 0)), 99, 5, lambda n: scores.append(V.bacc(y[te], predict(n, [X[i] for i in te]).argmax(1))))
            open(path("epochs2.txt"), "w").write(str(choose_epochs(scores))); say("score after each epoch:", np.round(scores, 4)); torch.cuda.empty_cache()
        epochs2 = int(open(path("epochs2.txt")).read()); say("epochs for stage 2:", epochs2)
    for k in range(V.N_FOLDS):
        if not run.is_done(f"fold{k}"):
            net = second_stage(np.flatnonzero(fold != k), 100 + k, epochs2); te = np.flatnonzero(fold == k)
            p = predict(net, [X[i] for i in te]); np.save(path(f"fold{k}.npy"), p); say(f"fold {k}", round(V.bacc(y[te], p.argmax(1)), 4))
            run.mark_done(f"fold{k}"); del net; torch.cuda.empty_cache()
    oof = np.zeros((len(y), C), np.float32)
    for k in range(V.N_FOLDS):
        oof[fold == k] = np.load(path(f"fold{k}.npy"))
    r = V.report(y, oof, prompts, fold); V.save_oof(path("oof"), tag, oof, r); say("two stages:", r)
    print("gain from stage 2:", V.compare(y, oof, np.load(path(f"oof/{tag}_stage1.npy")), prompts))
    if not run.is_done("final"):
        torch.save(half(second_stage(np.arange(len(y)), 200, epochs2)), path("final.pt")); run.mark_done("final")
    run.finish()

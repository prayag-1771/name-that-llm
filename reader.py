"""A language model as a reader: it sees one to four answers to the same prompt and names the author of each.

The model reads without the causal mask, so every word sees every answer. Only small LoRA layers and the
classifier are trained. The top layers are cut off: they serve next-word prediction and cost time.
Stage 1 learns from the Open Pool, stage 2 from the competition data, once per validation fold.
"""
import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # batches of changing length would otherwise leave gaps in the memory
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

import groups as G
import resumable
import validate as V
from pacing import Pace, choose_epochs

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, KEEP, RANK = env("MODEL", "Qwen/Qwen3-4B-Base"), env("KEEP", 24), env("RANK", 16)
GROUPS = env("GROUPS", 300_000)
TOKENS, STEP = env("TOKENS", 2048), env("STEP", 4096)  # padded word pieces in one batch, as many as fit into memory, and per GPU in one training step
LR1, LR2, MAX_H, PROBES = env("LR1", 2e-4), env("LR2", 5e-5), env("MAX_H", 8.0), env("PROBES", 12)
CKPT, HOLD = env("CKPT", 99), env("HOLD", 2000)  # layers recomputed to save memory (smaller batches without it are faster); rows set aside for pacing
COMPILE = env("COMPILE", 0)  # 1: turn the layers into faster code first, which takes a few minutes; not together with recomputed layers, see gpu.py
BYSOURCE = env("BYSOURCE", 0)  # 1: tell the loss how common each model is in the source of a passage
INSIDE = env("INSIDE", 0)  # 1: only models of the same company are rivals
SEED = env("SEED", 7)  # which pool passages are drawn; the passages set aside stay the same
START, EPOCHS2 = env("START", ""), env("EPOCHS2", 0)  # stage-1 weights of an earlier run to go on from; epochs of stage 2 (0: one trial decides)
SMOOTH, ONLY1 = env("SMOOTH", 0.05), env("ONLY1", 0)  # label smoothing; 1: stop after stage 1, for short trials
CON, CON_INSIDE, BANK = env("CON", 0.0), env("CON_INSIDE", 0), env("BANK", 2048)  # weight of the contrastive loss, see together(); 1: only models of the same company are pushed apart; passages remembered
CROP = env("CROP", 1.0)  # below 1: in stage 1 every reading sees only a random part of a passage, at least this share of it
SMOKE = env("SMOKE", 0)  # a few minutes with little data, to test the whole path
C, TARGETS = len(V.LABELS), ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fused_norms(lm):
    """PyTorch has the RMS norm as one operation. The library takes several, which cost a tenth of the training time on a T4 (jobs/t05-gpu-speed)."""
    for kind in {type(m) for m in lm.modules() if hasattr(m, "variance_epsilon")}:
        kind.forward = lambda self, x: F.rms_norm(x, (x.shape[-1],), self.weight, self.variance_epsilon)
    return lm


class Lora(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, dtype=torch.float32).uniform_(-1, 1) / base.in_features ** 0.5)
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, dtype=torch.float32))

    def forward(self, x):
        return self.base(x) + 2.0 * F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


def rank_of(state):
    """The rank of trained LoRA layers, read from their weights."""
    return next(len(v) for k, v in state.items() if k.endswith(".a"))


def widened(state, rank=0):
    """Trained weights for a reader with a larger rank (default: RANK). They compute the same as before; the new part starts like any untrained LoRA layer."""
    more = max(0, (rank or RANK) - rank_of(state))
    return {k: torch.cat([v, torch.empty(more, v.shape[1]).uniform_(-1, 1) / v.shape[1] ** 0.5]) if k.endswith(".a") else torch.cat([v, torch.zeros(len(v), more)], 1) if k.endswith(".b") else v for k, v in state.items()}


class Reader(nn.Module):
    def __init__(self, folder):
        super().__init__()
        cfg = AutoConfig.from_pretrained(folder); cfg.num_hidden_layers = KEEP
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[:KEEP]
        self.lm = fused_norms(AutoModel.from_pretrained(folder, config=cfg, dtype=torch.float16, attn_implementation="sdpa")).requires_grad_(False)
        for m in list(self.lm.layers.modules()):
            for name, child in list(m.named_children()):
                if name in TARGETS:
                    setattr(m, name, Lora(child))
        self.depths = sorted({max(1, round(KEEP * k / 8)) for k in range(1, 9)}); d = cfg.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(2 * len(self.depths)))
        self.alone, self.versus = nn.Linear(2 * len(self.depths) * d, C), nn.Linear(2 * len(self.depths) * d, C, bias=False)
        for h in (self.alone, self.versus):
            nn.init.zeros_(h.weight)
        if CON: self.place, self.bank = nn.Linear(2 * len(self.depths) * d, 128), None

    def forward(self, ids, mask, seg, last, grp):
        x = self.lm.embed_tokens(ids); pos = torch.arange(ids.shape[1], device=ids.device)[None]
        turn, see, feats, P = self.lm.rotary_emb(x, pos), mask[:, None, None, :], [], len(last)

        def run(layer, x):
            y = layer(x, attention_mask=see, position_ids=pos, position_embeddings=turn)
            return y[0] if isinstance(y, tuple) else y
        for n, layer in enumerate(self.lm.layers, 1):
            x = checkpoint(run, layer, x, use_reentrant=False, preserve_rng_state=False) if self.training and n <= CKPT else run(layer, x)
            if n in self.depths:
                h, s = x.flatten(0, 1).float(), seg.flatten()
                mean = torch.zeros(P + 1, h.shape[1], device=h.device).index_add(0, s, h)[1:] / torch.bincount(s, minlength=P + 1)[1:, None]
                feats += [self.norms[len(feats)](mean), self.norms[len(feats) + 1](h[last])]
        f = torch.cat(feats, -1) * 0.25; B = len(ids)
        if CON and self.training: self.seen = f
        n = torch.bincount(grp, minlength=B)[:, None]; centre = torch.zeros(B, f.shape[1], device=f.device).index_add(0, grp, f) / n
        return self.alone(F.dropout(f, 0.1, self.training)) + self.versus(F.dropout(f - centre[grp], 0.1, self.training))


def losses(scores, y, share, smooth=SMOOTH):
    """Cross-entropy per passage. share: log share of every model in the passage's source, or 0 if all are equally common."""
    lp = (scores + share).log_softmax(-1)
    return -(1 - smooth) * lp.gather(1, y[:, None])[:, 0] - smooth * (share.softmax(-1) * lp).sum(-1)


def rivals(y):
    """For losses(): one row per author, which leaves out all models of other companies."""
    return np.where(V.FAMILY[None] == V.FAMILY[:, None], 0, -1e4).astype(np.float32), y


def together(net, y, heat=0.1):
    """Contrastive loss per passage: passages by the same author should lie close together, all others far away. A batch holds only a few passages, so each
    one is also compared with the last BANK passages of earlier batches."""
    z, B = F.normalize(net.place(net.seen), dim=-1), len(y); net.seen = None; old, authors = net.bank or (z[:0].detach(), y[:0])
    near, who = z @ torch.cat([z, old]).T / heat, torch.cat([y, authors]); itself = torch.eye(B, len(who), dtype=torch.bool, device=y.device); same = (who[None] == y[:, None]) & ~itself
    out = itself
    if CON_INSIDE: company = torch.as_tensor(V.FAMILY, device=y.device); out = out | (company[who][None] != company[y][:, None])
    net.bank = torch.cat([z.detach(), old])[:BANK], who[:BANK]
    return -(near.masked_fill(out, -1e4).log_softmax(1) * same).sum(1) / same.sum(1).clamp(min=1)


def main():
    run, t0 = resumable.Run(), time.time()
    say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    os.makedirs(os.path.join(run.dir, "oof"), exist_ok=True); path = lambda n: os.path.join(run.dir, n)
    devs = [d for d in env("DEVICES", ",".join(f"cuda:{g}" for g in range(torch.cuda.device_count()))).split(",") if d]
    tag, gpus = MODEL.split("/")[-1].lower(), len(devs); assert gpus, "no GPU"
    folder = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"], ignore_patterns=["consolidated*"]); say(MODEL, "ready,", gpus, torch.cuda.get_device_name(0))
    tok = AutoTokenizer.from_pretrained(folder); lay = G.Layout(tok)
    _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
    fold, X, threads = V.folds(prompts), G.tokenise(tok, text), ThreadPoolExecutor(gpus)
    nets = []
    for g in range(gpus):
        torch.manual_seed(1); nets.append(Reader(folder).to(devs[g]))
    learn = [[p for p in n.parameters() if p.requires_grad] for n in nets]; names = [k for k, p in nets[0].named_parameters() if p.requires_grad]
    say(f"{sum(p.numel() for p in learn[0]) / 1e6:.1f} million trained weights, memory GB", [round(torch.cuda.memory_allocated(d) / 1e9, 1) for d in devs])

    def spread():
        with torch.no_grad():
            for other in learn[1:]:
                for a, b in zip(other, learn[0]): a.copy_(b, non_blocking=True)

    get = lambda: {k: p.detach().cpu().clone() for k, p in zip(names, learn[0])}

    def put(state):
        with torch.no_grad():
            for k, p in zip(names, learn[0]): p.copy_(state[k])
        spread()

    def batch(X, b, g):
        *t, rows = lay.arrays(X, b)
        return [torch.from_numpy(a).to(devs[g], non_blocking=True) for a in t], rows

    def steps(X, epochs, size, seed):
        """Steps of `size` padded word pieces per GPU, cut into batches that fit into memory."""
        t = min(TOKENS, size); return G.steps(epochs, lay.length(X), t, gpus * (size // t), np.random.default_rng(seed))

    def compile_layers():
        import gpu
        t, start, real = time.time(), get(), sorted((b for s in steps(X, [G.split_all(everything, y, prompts, 0)], TOKENS, 0) for b in s), key=len)
        gpu.compile_layers(nets, lambda n: n.lm.layers, (real[-1], real[len(real) // 2], real[0][:1], real[-1][:1]), lambda n, g, b: n(*batch(X, b, g)[0]).float().sum()); put(start); say(f"layers compiled in {time.time() - t:.0f} s")

    def predict(X, plan):
        """Log-probabilities for every row that appears in the plan (each row once)."""
        for n in nets: n.eval()
        out = np.full((len(X), C), np.nan, np.float32)
        todo = [m for s in G.steps([plan], lay.length(X), TOKENS * 2, 1, np.random.default_rng(0)) for m in s]

        def work(g):
            with torch.no_grad():
                for b in todo[g::gpus]:
                    a, rows = batch(X, b, g); out[rows] = nets[g](*a).float().log_softmax(-1).cpu().numpy()
        list(threads.map(work, range(gpus)))
        for n in nets: n.train()
        return out

    def fit(X, y, plan, lr, cw=None, resume=False, pace=None, probe=None, each=None, seed=0, share=None):
        opt = torch.optim.AdamW(learn[0], lr=lr, weight_decay=0.01); total, warm = len(plan), max(1, len(plan) // 10)
        shape = pace.lr if pace else lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        step, scale, good, avg, skipped, used = 0, 2.0 ** 13, 0, None, 0, 0.0
        cw, (table, source) = np.ones(C, np.float32) if cw is None else cw, share or (np.zeros((1, C), np.float32), np.zeros(len(y), int))
        if resume and (ck := run.load()):
            put(ck["net"]); opt.load_state_dict(ck["opt"]); step, scale, used = ck["step"], ck["scale"], ck["used"]; pace.load(ck["pace"]); say("resumed at step", step)
        for n in nets: n.train(); n.bank = None
        t, first = time.time(), step

        def work(g, micro, scale, norm):
            loss = 0.0
            for b in micro[g::gpus]:
                a, rows = batch(X, b, g); target = torch.as_tensor(y[rows], device=devs[g]); w = torch.as_tensor(cw[y[rows]], device=devs[g])
                each_l = losses(nets[g](*a).float(), target, torch.as_tensor(table[source[rows]], device=devs[g]))
                l = ((each_l + CON * together(nets[g], target) if CON else each_l) * w).sum() / norm
                (l * scale).backward(); loss += l.item()
            return loss
        while step < total and not (pace and pace.done(step)):
            micro = plan[step]; norm = float(sum(cw[y[i]] for b in micro for s in b for i in s))
            loss = sum(threads.map(lambda g: work(g, micro, scale, norm), range(gpus)))
            with torch.no_grad():
                for other in learn[1:]:
                    for a, b in zip(learn[0], other):
                        if b.grad is not None: a.grad = b.grad.to(a.device) if a.grad is None else a.grad.add_(b.grad.to(a.device)); b.grad = None
                for p in learn[0]:
                    if p.grad is not None: p.grad.div_(scale)
            size = nn.utils.clip_grad_norm_(learn[0], 1.0)
            if torch.isfinite(size):
                for group in opt.param_groups: group["lr"] = lr * shape(step)
                opt.step(); spread(); good += 1; avg = loss if avg is None else 0.98 * avg + 0.02 * loss
                if good % 500 == 0: scale = min(scale * 2, 2.0 ** 16)
            else:
                scale, skipped, good = scale / 2, skipped + 1, 0
                if scale < 1: raise RuntimeError("gradients are not finite")
            opt.zero_grad(set_to_none=True); step += 1; h = (time.time() - t) / 3600
            if pace and step % 20 == 0: pace.clock(step, used + h, h / (step - first))
            if step % (100 if resume else 10 ** 9) == 0:
                s = h * 3600 / (step - first); say(f"step {step}/{total} loss {avg:.3f}, {s:.2f} s/step, at most {(min(total, pace.end) - step) * s / 60:.0f} min left, skipped {skipped}")
            if probe and step % max(1, total // PROBES) == 0 and step < pace.tail:
                v = probe(); pace.probe(step, v); say(f"held-out score at step {step}: {v:.4f}", f"-> winding down, {pace.why}" if pace.tail == step else "")
            if each and step in each[0]: each[1]()
            if resume and (run.should_save() or run.out_of_time()):
                st = {"net": get(), "opt": opt.state_dict(), "step": step, "scale": scale, "used": used + (time.time() - t) / 3600, "pace": pace.state()}
                run.pause(st) if run.out_of_time() else run.save(st)
        return step

    def test_rows(rows, seed=5):
        """Scores for every row when it is read alone, in pairs and in fours."""
        return {k: predict(X, G.split_all(rows, y, prompts, seed, k))[rows] for k in (1, 2, 4)}

    def results(kind, outs):
        outs = {**{f"k{k}": v for k, v in outs.items()}, "mix": np.mean([outs[k] for k in (1, 2, 4)], 0)}
        for k, v in outs.items():
            r = V.report(y, v, prompts, fold); V.save_oof(path("oof"), f"{tag}_{kind}_{k}", v, r); say(kind, k, r)
        print("pairs against alone:", V.compare(y, outs["k2"], outs["k1"], prompts), flush=True)
        return outs

    def second_stage(rows, seed, epochs, each=None):
        if run.out_of_time():
            run.pause({})
        put(torch.load(path("stage1.pt"))); rows = rows[:200] if SMOKE else rows
        eps = [G.split_all(rows, y, prompts, seed * 100 + e) for e in range(epochs)]
        plan = [steps(X, [e], STEP // 2, seed) for e in eps]
        fit(X, y, [s for e in plan for s in e], LR2, each=(set(np.cumsum([len(e) for e in plan]).tolist()), each) if each else None, share=rivals(y) if INSIDE else None)

    everything = np.arange(len(y))
    if COMPILE and not CKPT: compile_layers()
    if not run.is_done("stage1"):
        if not run.state.get("ckpt"):
            if START: put(widened(torch.load(G.find(START)))); say("going on from", G.find(START))
            start, big = get(), sorted(range(len(X)), key=lambda i: -len(X[i]))[:40]
            t = time.time(); m = [[np.array(big[a:a + 4])] * max(1, TOKENS // lay.length(X)(big[a:a + 4])) for a in range(0, 4 * gpus, 4)]
            fit(X, y, [m] * 4, LR1); say(f"largest batches: {(time.time() - t) / 4:.1f} s/step, peak memory GB", [round(torch.cuda.max_memory_allocated(d) / 1e9, 1) for d in devs])
            assert np.isfinite(predict(X, G.split_all(everything[:40], y, prompts, 0))[:40]).all(); put(start); say("rehearsal passed")
        pool = G.Pool(hold_rows=600 if SMOKE else HOLD); plan = pool.plan(3600 if SMOKE else GROUPS, SEED); cw = G.class_weights(plan, pool.y)
        use = np.unique(np.concatenate(plan + pool.hold)); PX = [None] * len(pool.y)
        for i, x in zip(use, G.tokenise(tok, pool.text[use])): PX[i] = x
        assert CROP == 1 or not BYSOURCE, "parts of passages do not know their source"
        QX, qy, plan = G.crops(PX, pool.y, plan, CROP, np.random.default_rng([SEED, 3])) if CROP < 1 else (PX, pool.y, plan)
        st = steps(QX, [plan], STEP, 11)
        say(f"{len(plan)} groups, {sum(map(len, plan))} passages, {len(st)} steps; class weights", cw.round(2).tolist())
        hold = np.concatenate(pool.hold); pace = Pace(len(st), max_hours=MAX_H)
        fit(QX, qy, st, LR1, cw, resume=True, pace=pace, probe=lambda: V.bacc(pool.y[hold], predict(PX, pool.hold)[hold].argmax(1)),
            share=(pool.shares(plan, cw), pool.source) if BYSOURCE else rivals(qy) if INSIDE else None)
        torch.save(get(), path("stage1.pt")); results("stage1", test_rows(everything)); run.mark_done("stage1")
    if ONLY1:
        run.finish(); return
    if EPOCHS2 and not os.path.exists(path("epochs2.txt")): open(path("epochs2.txt"), "w").write(str(EPOCHS2))
    if not os.path.exists(path("epochs2.txt")):  # one trial on prompts set aside from fold 0's training rows decides the epochs
        inner = np.isin(prompts, sorted(set(prompts[fold != 0]))[::5]) & (fold != 0); te, scores = np.flatnonzero(inner), []
        second_stage(np.flatnonzero(~inner & (fold != 0)), 99, 2 if SMOKE else 4,
                     lambda: scores.append(V.bacc(y[te], predict(X, G.split_all(te, y, prompts, 5, 2))[te].argmax(1))))
        open(path("epochs2.txt"), "w").write(str(choose_epochs(scores))); say("score after each epoch:", np.round(scores, 4))
    epochs2 = int(open(path("epochs2.txt")).read())
    for k in range(V.N_FOLDS):
        if not run.is_done(f"fold{k}"):
            second_stage(np.flatnonzero(fold != k), 1 + k, epochs2); te = np.flatnonzero(fold == k); o = test_rows(te)
            np.savez(path(f"fold{k}.npz"), **{f"k{s}": v for s, v in o.items()}); say(f"fold {k}", {s: round(V.bacc(y[te], v.argmax(1)), 4) for s, v in o.items()}); run.mark_done(f"fold{k}")
    outs = {s: np.zeros((len(y), C), np.float32) for s in (1, 2, 4)}
    for k in range(V.N_FOLDS):
        z = np.load(path(f"fold{k}.npz"))
        for s in outs: outs[s][fold == k] = z[f"k{s}"]
    outs = results("both", outs); print("gain from stage 2:", V.compare(y, outs["mix"], np.load(path(f"oof/{tag}_stage1_mix.npy")), prompts))
    if not run.is_done("final"):
        second_stage(everything, 9, epochs2); torch.save(get(), path("final.pt")); run.mark_done("final")
    run.finish()

"""Which way of imitating the authors teaches a model most in the same GPU time?

Every design trains the same small language model on the public pool for the same number of minutes, one design per GPU.
All are judged on the competition's own passages: how often they pick the right model of a company, and what they add to
the published predictions of a strong public system. Finished designs are kept, so the job can continue in a later session.
"""
import gc, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
import pandas as pd
import torch

import groups as G
import resumable
import study
import validate as V

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, MINUTES, TOKENS, LR, EVERY = env("MODEL", "Qwen/Qwen3-1.7B-Base"), env("MINUTES", 45.0), env("TOKENS", 2048), env("LR", 2e-4), env("EVERY", 1)
DATA, DESIGN, DEVICE, C, END = env("DATA", "/tmp/pilot"), env("DESIGN", ""), env("DEVICE", "cuda"), len(V.LABELS), 151643  # END: Qwen's neutral token, starts every passage
FAMILY = [np.flatnonzero(V.FAMILY == V.FAMILY[c]) for c in range(C)]; PAIRED = [c for c in range(C) if len(FAMILY[c]) > 1]
DESIGNS = {"reader": {"kind": "reader"},                                # looks at the whole passage and names the author
           "names": {"kind": "names"},                                  # one read per author, the published way
           "one read, faster": {"kind": "shifts"},                      # one read for all authors
           "faster, four pieces": {"kind": "shifts", "pieces": 4},      # the author must also be found from every quarter of a passage
           "faster, siblings only": {"kind": "shifts", "inside": 1},    # learns to choose inside a company only
           "faster, sharpness": {"kind": "shifts", "sharp": 1},         # authors may also differ in how closely they follow what the model expects
           "faster, learning rate 4e-4": {"kind": "shifts", "lr": 4e-4},  # twice as high
           "faster, rank 64": {"kind": "shifts", "rank": 64},           # a larger trained part, usually 16
           "four pieces, complete prompts": {"kind": "shifts", "pieces": 4, "full": 12},  # learns only from prompts that at least 12 of the 18 models answered
           "four pieces, in a row": {"kind": "shifts", "pieces": 4, "row": 1}}  # reads up to four answers to a prompt one after the other, so it knows the topic from the second one on
FIRST = ("one read", "one read, and reader", "one read, more imitation")  # trained with the first version of imitator.py: same calculation, but slower. Two also named the author like a reader, or gave the next word 20 times the weight
DESIGNS = {k: v for k, v in DESIGNS.items() if k in env("ONLY", ";".join(DESIGNS)).split(";")}
csv = os.path.join(resumable.data("name-that-llm"), "train.csv"); _, text, y, prompts = V.load(csv); t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


class Texts:
    def __init__(self, ids, start): self.ids, self.start, self.size = ids, start, np.diff(start)
    def __getitem__(self, i): return self.ids[self.start[i]:self.start[i + 1]]
    def __len__(self): return len(self.size)


def prepare(folder):
    """Word pieces of all passages, the common words and every author's habits: once for all designs."""
    import imitator
    from transformers import AutoTokenizer
    tok, p = AutoTokenizer.from_pretrained(folder), G.read_pool(); yp, w = p["model"].map(V.LABELS.index).to_numpy(), p["w"].clip(0.05, 5).to_numpy(float); flat = lambda X: (np.concatenate(X), np.r_[0, np.cumsum([len(x) for x in X])])
    g = pd.factorize(p["prompt_canon"])[0]; full = np.where(np.bincount(g)[g] <= 60, np.bincount(np.unique(g * C + yp) // C, minlength=g.max() + 1)[g], 0); plan, plan_start = flat(G.Pool().plan(40_000, 7))  # full: how many models answered the prompt of a passage
    ids, start = flat(G.tokenise(tok, p["text"])); test, test_start = flat(G.tokenise(tok, text)); common, habit = imitator.habits(ids, start, yp, w); names, name_start = flat([np.array(tok(f"Model: {m}\n", add_special_tokens=False)["input_ids"]) for m in V.LABELS])
    os.makedirs(DATA, exist_ok=True); np.savez(f"{DATA}/data.npz", seen=np.unique(ids), ids=ids, start=start, y=yp, w=w, test=test, test_start=test_start, common=common, habit=habit, names=names, name_start=name_start, full=full, plan=plan, plan_start=plan_start, gap=tok("\n\n---\n\n", add_special_tokens=False)["input_ids"]); say(len(yp), "pool passages,", len(ids), "word pieces,", int((full >= 12).sum()), "passages answer a prompt that at least 12 models answered")


def batches(rows, size, reads, rng):
    """Passages of similar length together, at most TOKENS padded word pieces per batch."""
    for a in range(0, len(rows), 512):
        part, out, batch = rows[a:a + 512], [], []
        for i in part[np.argsort(size[part], kind="stable")]:
            if batch and (reads[batch].sum() + reads[i]) * size[i] > TOKENS: out.append(batch); batch = []
            batch.append(i)
        out.append(batch); yield from (out[j] for j in rng.permutation(len(out)))


def in_a_row(net, X, groups, gap, last=False):
    """Several answers to one prompt in one row. Every word is scored after everything that stands before it, so a passage knows the answers before it, but not those after it.
    Returns the log-probabilities of all words under every author, and the number of their passage. last: only the last answer of every row counts."""
    rows, n = [], 0
    for s in groups:
        ids, of = [[END]], [[0]]
        for j, i in enumerate(s):
            if counts := not last or j == len(s) - 1: n += 1
            ids += [X[i], gap]; of += [np.full(len(X[i]), n if counts else 0), np.zeros(len(gap), int)]
        rows.append((np.concatenate(ids[:-1]), np.concatenate(of[:-1])))
    ids = np.full((len(rows), max(len(a) for a, _ in rows)), END); of = np.zeros(ids.shape, int); dev = net.heat.device
    for r, (a, b) in enumerate(rows): ids[r, :len(a)], of[r, :len(a)] = a, b
    return net(torch.as_tensor(ids, device=dev), torch.as_tensor(of > 0, device=dev))[0], torch.as_tensor(of[of > 0] - 1, device=dev)


def train():
    """One design on one GPU: MINUTES of training, then the competition's passages."""
    from torch.nn import functional as F
    from transformers import AutoTokenizer
    import imitator
    import reader
    z, how, dev = np.load(f"{DATA}/data.npz"), DESIGNS[DESIGN], DEVICE; kind, yp, w = how["kind"], z["y"], z["w"]; X, T, N, folder = Texts(z["ids"], z["start"]), Texts(z["test"], z["test_start"]), Texts(z["names"], z["name_start"]), env("FOLDER", "")
    torch.manual_seed(1); lay, lr = G.Layout(AutoTokenizer.from_pretrained(folder)), how.get("lr", LR); reader.RANK = how.get("rank", reader.RANK)
    net = (reader.Reader(folder) if kind == "reader" else imitator.Names(folder) if kind == "names" else imitator.Shifts(folder, z["common"], z["habit"], z["seen"], sharp=how.get("sharp", 0), warm=how.get("pieces", 1) > 1)).to(dev); learn = [p for p in net.parameters() if p.requires_grad]
    put = lambda a: torch.as_tensor(a, device=dev); many, gap = how.get("row", 0), z["gap"]; length = lambda X: lambda s: 1 + sum(len(X[i]) + len(gap) for i in s) - len(gap)

    def padded(seqs, skip):
        """One row per sequence. The mask marks the passage's own words; the first `skip` of a row belong to something else."""
        ids, mask = np.full((len(seqs), max(map(len, seqs))), END), np.zeros((len(seqs), max(map(len, seqs))), bool)
        for r, (s, k) in enumerate(zip(seqs, skip)): ids[r, :len(s)] = s; mask[r, k:len(s)] = True
        return put(ids), put(mask)

    def read(X, rows, authors=None):
        """Scores of the network for some passages. authors: for every passage the names it is read under."""
        if kind == "reader": return net(*[put(a) for a in lay.arrays(X, [np.array([i]) for i in rows])[:-1]]).float()
        if kind == "shifts": return net(*padded([np.r_[END, X[i]] for i in rows], [1] * len(rows)))
        return net(*padded([np.r_[N[c], X[i]] for i, a in zip(rows, authors) for c in a], [len(N[c]) for a in authors for c in a]))

    def loss(rows):
        if many: i = np.concatenate(rows); share = put(balance[yp[i]]); return (imitator.losses(net, *in_a_row(net, X, rows, gap), put(yp[i]), 1, 0, how["pieces"]) * share).sum() / share.sum()
        t = put(yp[rows]); n = len(rows)
        if kind == "reader": return reader.losses(read(X, rows), t, torch.zeros(1, C, device=dev)).mean()
        if kind == "shifts": return imitator.losses(net, *read(X, rows), t, 1, how.get("inside", 0), how.get("pieces", 1)).mean()
        authors = [FAMILY[yp[i]] for i in rows]; who, at = put(np.concatenate(authors)), put(np.repeat(np.arange(n), [len(a) for a in authors])); slot = put(np.concatenate([np.arange(len(a)) for a in authors]))
        lp, row = read(X, rows, authors); grid = torch.full((n, 5), -1e4, device=dev).index_put((at, slot), net.verdict(lp, row, who)); true = who == t[at]; keep = true[row]; own, row = lp[keep], at[row[keep]]
        return F.cross_entropy(grid, slot[true]) - (own / torch.bincount(row, minlength=n)[row]).sum() / n  # mean per word, then per passage

    opt = torch.optim.AdamW(learn, lr=lr, weight_decay=0.01); rng = np.random.default_rng(7); scale, step, seen, skipped, avg = 2.0 ** 13, 0, 0, 0, None
    rows = rng.permutation(np.concatenate([rng.choice(i := np.flatnonzero((yp == c) & (z["full"] >= how.get("full", 0))), 12_000, p=w[i] / w[i].sum()) for c in (PAIRED if kind == "names" or how.get("inside") else range(C))]))
    size, reads = X.size + (12 if kind == "names" else 3), np.array([len(f) for f in FAMILY])[yp] if kind == "names" else np.ones(len(yp), int); todo = batches(rows, size, reads, rng)
    if many: plan = np.split(z["plan"], z["plan_start"][1:-1]); balance = G.class_weights(plan, yp); todo = (b for s in G.steps([plan], length(X), TOKENS, 1, rng) for b in s)
    net.train(); start = time.time()
    for b in todo:
        part = (time.time() - start) / (60 * MINUTES)
        if part >= 1: break
        for g in opt.param_groups: g["lr"] = lr * min(1, max(part / 0.05, 0.02), (1 - part) / 0.2)
        try: l = loss(b); (l * scale).backward()
        except torch.cuda.OutOfMemoryError: l = None
        if l is None:  # outside of "except", because the error itself keeps memory in use
            assert kind != "reader" and imitator.CKPT < 28, "the memory of the GPU is too small"
            imitator.CKPT += 4; opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); say(DESIGN, f"not enough memory, so {imitator.CKPT} layers are computed twice"); continue
        for p in learn:
            if p.grad is not None: p.grad.div_(scale)
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(learn, 1.0)): opt.step(); avg = l.item() if avg is None else 0.98 * avg + 0.02 * l.item()
        else: scale, skipped = scale / 2, skipped + 1
        opt.zero_grad(set_to_none=True); step += 1; seen += sum(map(len, b)) if many else len(b)
        if step % 200 == 0 or step == 5: say(DESIGN, f"step {step}, {seen} passages, loss {avg:.3f}, {(time.time() - start) / step:.2f} s/step, skipped {skipped}, memory {torch.cuda.max_memory_allocated() / 1e9 if dev == 'cuda' else 0:.1f} GB")
    net.eval(); out, words, begin = {"seen": seen}, int(T.size.max()), time.time(); every = np.arange(0, len(y), EVERY); W = {c: r[np.isin(r, every)] for c, r in study.worth_reading(csv, G.find("e11b_oof_rows.csv")).items()}
    with torch.no_grad():
        if kind == "names":
            for name, F_ in study.COMPANY.items():
                lp_all = np.full((len(W[name]), len(F_), words), np.nan, np.float32); spot = {i: k for k, i in enumerate(W[name])}
                for b in batches(W[name], T.size + 12, np.full(len(y), len(F_)), rng):
                    lp, row = read(T, b, [F_] * len(b)); lp, row = lp.cpu().numpy(), row.cpu().numpy(); first = np.r_[0, np.cumsum(np.bincount(row))]
                    for k, i in enumerate(b):
                        for q in range(len(F_)): r = k * len(F_) + q; lp_all[spot[i], q, :T.size[i]] = lp[first[r]:first[r + 1]]
                out["words " + name] = lp_all
        else:
            for k in (1, 2, 4) if many else (1,):  # answers that are read together, every passage once as the last one
                tag, total, lp_all = f" k{k}" if k > 1 else "", np.full((len(y), C), np.nan, np.float32), np.full((len(y), C, words), np.nan, np.float32); turns = [np.roll(s, -j) for s in G.split_all(every, y, prompts, 5, k) for j in range(len(s))]
                for b in (b for s in G.steps([turns], length(T), TOKENS, 1, rng) for b in s) if many else batches(every, T.size + 3, np.ones(len(y), int), rng):
                    r = in_a_row(net, T, b, gap, True) if many else read(T, b); b = [s[-1] for s in b] if many else b
                    if kind == "reader": total[b] = r.log_softmax(1).cpu().numpy(); continue
                    lp, of = r; total[b] = net.verdict(lp, of, len(b)).log_softmax(1).cpu().numpy(); lp, first = lp.cpu().numpy().T, np.r_[0, np.cumsum(T.size[b])]
                    for j, i in enumerate(b): lp_all[i, :, :T.size[i]] = lp[:, first[j]:first[j + 1]]
                out["all" + tag] = total
                if kind == "shifts": out.update({"words " + name + tag: lp_all[W[name]][:, F_] for name, F_ in study.COMPANY.items()})
    out["speed"] = (sum(map(len, W.values())) if kind == "names" else len(every)) / (time.time() - begin)  # passages per second; names: a passage counts once per company that reads it
    for name in study.COMPANY:
        out["rows " + name] = W[name]
        for tag in ("", " k2", " k4"):
            if "words " + name + tag in out: a = out.pop("words " + name + tag).astype(float); out["sum " + name + tag] = np.nansum(a, 2); out["features " + name + tag] = np.array([study.token_features(p[:, np.isfinite(p[0])]) for p in a])
    if kind == "shifts":  # predict.py can read other passages with these two files
        torch.save({k: p.detach().cpu() for k, p in net.named_parameters() if p.requires_grad}, env("OUT", "out.npz")[:-4] + ".pt"); np.savez(os.path.join(os.path.dirname(env("OUT", "out.npz")), "words.npz"), common=z["common"], habit=z["habit"], seen=z["seen"])
    np.savez_compressed(env("OUT", "out.npz"), **out); say(DESIGN, f"finished: {step} steps, {seen} passages")


def report(run):
    """Every design as a judge between the models of one company, on the public system's own test-like draws."""
    S = study.Study(csv, G.find("e11b_oof_rows.csv")); done = sorted((d for d in [*DESIGNS, *FIRST] if run.is_done(d)), key=lambda d: (d != "reader", d not in FIRST)); mine = {n: np.flatnonzero(np.isin(y, study.COMPANY[n])) for n in ("claude", "gemini", "gpt")}
    judges, raw, sure, info, sized = {}, {}, {}, {}, {}; names = np.unique(prompts); at = np.searchsorted(names, prompts); draws = np.random.default_rng(V.SEED).integers(0, len(names), (2000, len(names)))
    for design in done:
        z = np.load(os.path.join(run.dir, design + ".npz")); ways = {"": design, " k2": design + ", in pairs", " k4": design + ", in fours"}
        for tag, d in ways.items():
            if tag and "features claude" + tag not in z: continue
            sure[d] = np.full(len(y), np.nan); ok = np.isfinite(z["all" + tag][:, 0]) if "all" in z else []; info[d] = f"{int(z['seen'])} passages, reads {float(z['speed']):.1f} per second" + (f", all 18: {V.bacc(y[ok], z['all' + tag][ok].argmax(1)):.3f}" if len(ok) else "")
            for name, own in mine.items():
                F, rows = study.COMPANY[name], z["rows " + name]; own = own[np.isin(own, rows)]; words = "features " + name in z; score = z["sum " + name + tag] if words else z["all"][rows][:, F]
                H = S.judge(z["features " + name + tag] if words else score - score.mean(1, keepdims=True), rows, F, 0.03 if words else 0.003); judges[d, name], sure[d][own] = (F, H), H[own, np.searchsorted(F, y[own])]; raw[d, name] = np.zeros(H.shape); raw[d, name][rows] = score
        if ways[" k4"] in sure: sized[ways[" k4"]] = [(study.COMPANY[n], {k: judges[ways[t], n][1] for k, t in ((1, ""), (2, " k2"), (4, " k4"))}) for n in mine]
    print(f"\npublic system {S.P.score(S.P.lp):.4f}. Right when the company is known: the raw scores, after a small head learned on other prompts, and together with the reader"); best = next((d for d in ("faster, four pieces", "one read") if d in sure), None)
    for d in sure:
        right = lambda name, s: V.bacc(y[mine[name]], np.array(study.COMPANY[name])[s[mine[name]].argmax(1)]); line = f"average log-probability of the right model {np.nanmean(sure[d]):.4f}"
        if best and d != best:
            gap = sure[d] - sure[best]; ok = np.isfinite(gap); n, s = np.bincount(at[ok], minlength=len(names)), np.bincount(at[ok], gap[ok], len(names)); b = s[draws].sum(1) / n[draws].sum(1); line += f", against '{best}' {gap[ok].mean():+.4f} ({np.percentile(b, 5):+.4f} to {np.percentile(b, 95):+.4f})"
        print(f"\n{d}: {info[d]} | " + " | ".join(f"{n} {right(n, raw[d, n]):.3f} {right(n, judges[d, n][1]):.3f}" + (f" {right(n, judges[d, n][1] + judges['reader', n][1]):.3f}" if "reader" in done and d != "reader" else "") for n in mine) + f"\n  {line}"); S.line("added to the public system", [judges[d, n] for n in mine])
        if d in sized: S.line("the way that fits the size of the group", sized[d])


if DESIGN: train()
elif __name__ == "__main__":
    run, hours, lock = resumable.Run(), [], Lock(); from huggingface_hub import snapshot_download
    folder = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]); prepare(folder); gpus = env("GPUS", 0) or subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "); todo = [d for d in DESIGNS if not run.is_done(d)]

    def work(g):
        while todo and time.time() + 60 * MINUTES + 3600 * max(hours, default=0.25) < run.deadline:
            d, t = todo.pop(0), time.time(); path = os.path.join(os.path.dirname(os.path.abspath(resumable.__file__)), "")
            e = dict(os.environ, PYTHONPATH=os.pathsep.join([path, os.environ.get("PYTHONPATH", "")]), CUDA_VISIBLE_DEVICES=str(g), NTL_DESIGN=d, NTL_FOLDER=folder, NTL_OUT=os.path.join(run.dir, d + ".npz"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            r = subprocess.run([sys.executable, "-u", "-c", "import train"], env=e, capture_output=True, text=True, encoding="utf-8", errors="replace"); hours.append((time.time() - t) / 3600 - MINUTES / 60)
            with lock: print(r.stdout[-6000:] if not r.returncode else f"{d} FAILED\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}", flush=True); run.mark_done(d if not r.returncode else d + " failed")
    list(ThreadPoolExecutor(gpus).map(work, range(gpus))); report(run)
    if all(run.is_done(d) or run.is_done(d + " failed") for d in DESIGNS): run.finish()
    else: print("[run] PAUSED: some designs are left for the next session", flush=True)

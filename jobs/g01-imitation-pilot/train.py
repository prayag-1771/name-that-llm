"""Which way of imitating the authors teaches a model most in the same GPU time?

Every design trains the same small language model on the public pool for the same number of minutes, one design per GPU.
All are judged on the competition's own passages: how often they pick the right model of a company, and what they add to
the published predictions of a strong public system. Finished designs are kept, so the job can continue in a later session.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np

import groups as G
import resumable
import study
import validate as V

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODEL, MINUTES, TOKENS, LR, EVERY = env("MODEL", "Qwen/Qwen3-1.7B-Base"), env("MINUTES", 45.0), env("TOKENS", 2048), env("LR", 2e-4), env("EVERY", 1)
DATA, DESIGN, C, END = env("DATA", "/tmp/pilot"), env("DESIGN", ""), len(V.LABELS), 151643  # END: Qwen's neutral token, starts every passage
FAMILY = [np.flatnonzero(V.FAMILY == V.FAMILY[c]) for c in range(C)]; PAIRED = [c for c in range(C) if len(FAMILY[c]) > 1]
DESIGNS = {"names": {"kind": "names", "lm": 1},                                               # one read per author, the published way
           "one read": {"kind": "shifts", "lm": 1},                                           # one read for all authors
           "one read, and reader": {"kind": "shifts", "lm": 1, "pooled": True},               # one model that does both
           "one read, more imitation": {"kind": "shifts", "lm": 20},                          # lm: weight of predicting the next word against picking the author
           "reader": {"kind": "reader"},                                                      # looks at the whole passage and names the author
           "one read, siblings only": {"kind": "shifts", "lm": 1, "inside": True}}            # learns to choose inside a company only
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
    ids, start = flat(G.tokenise(tok, p["text"])); test, test_start = flat(G.tokenise(tok, text)); common, habit = imitator.habits(ids, start, yp, w); names, name_start = flat([np.array(tok(f"Model: {m}\n", add_special_tokens=False)["input_ids"]) for m in V.LABELS])
    os.makedirs(DATA, exist_ok=True); np.savez(f"{DATA}/data.npz", ids=ids, start=start, y=yp, w=w, test=test, test_start=test_start, common=common, habit=habit, names=names, name_start=name_start); say(len(yp), "pool passages,", len(ids), "word pieces")


def batches(rows, size, reads, rng):
    """Passages of similar length together, at most TOKENS padded word pieces per batch."""
    for a in range(0, len(rows), 512):
        part, out, batch = rows[a:a + 512], [], []
        for i in part[np.argsort(size[part], kind="stable")]:
            if batch and (reads[batch].sum() + reads[i]) * size[i] > TOKENS: out.append(batch); batch = []
            batch.append(i)
        out.append(batch); yield from (out[j] for j in rng.permutation(len(out)))


def train():
    """One design on one GPU: MINUTES of training, then the competition's passages."""
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer
    import imitator
    import reader
    z, how, dev = np.load(f"{DATA}/data.npz"), DESIGNS[DESIGN], "cuda"; kind, yp, w = how["kind"], z["y"], z["w"]; X, T, N, folder = Texts(z["ids"], z["start"]), Texts(z["test"], z["test_start"]), Texts(z["names"], z["name_start"]), env("FOLDER", "")
    torch.manual_seed(1); lay = G.Layout(AutoTokenizer.from_pretrained(folder)); same = torch.as_tensor(V.FAMILY[None] == V.FAMILY[:, None], device=dev)
    net = (reader.Reader(folder) if kind == "reader" else imitator.Names(folder) if kind == "names" else imitator.Shifts(folder, z["common"], z["habit"], how.get("pooled", False))).to(dev); learn = [p for p in net.parameters() if p.requires_grad]
    put = lambda a: torch.as_tensor(a, device=dev)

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
        t = put(yp[rows]); n = len(rows)
        if kind == "reader": return reader.losses(read(X, rows), t, torch.zeros(1, C, device=dev)).mean()
        if kind == "shifts":
            lp, row, pooled = read(X, rows); s = net.verdict(lp, row, n); own = lp.gather(1, t[row][:, None])[:, 0]
            if how.get("inside"): s = s.masked_fill(~same[t], -1e4)
            l = F.cross_entropy(s, t)
            if pooled is not None: l = l + reader.losses(pooled, t, torch.zeros(1, C, device=dev)).mean()
        else:
            authors = [FAMILY[yp[i]] for i in rows]; who, at = put(np.concatenate(authors)), put(np.repeat(np.arange(n), [len(a) for a in authors])); slot = put(np.concatenate([np.arange(len(a)) for a in authors]))
            lp, row = read(X, rows, authors); grid = torch.full((n, 5), -1e4, device=dev).index_put((at, slot), net.verdict(lp, row, who)); true = who == t[at]
            l = F.cross_entropy(grid, slot[true]); keep = true[row]; own, row = lp[keep], at[row[keep]]
        return l - how["lm"] * (own / torch.bincount(row, minlength=n)[row]).sum() / n  # mean per word, then per passage

    opt = torch.optim.AdamW(learn, lr=LR, weight_decay=0.01); rng = np.random.default_rng(7); scale, step, seen, skipped, avg = 2.0 ** 13, 0, 0, 0, None
    rows = rng.permutation(np.concatenate([rng.choice(np.flatnonzero(yp == c), 12_000, p=w[yp == c] / w[yp == c].sum()) for c in (PAIRED if kind == "names" else range(C))]))
    size, reads = X.size + (12 if kind == "names" else 3), np.array([len(f) for f in FAMILY])[yp] if kind == "names" else np.ones(len(yp), int); net.train(); start = time.time()
    for b in batches(rows, size, reads, rng):
        part = (time.time() - start) / (60 * MINUTES)
        if part >= 1: break
        for g in opt.param_groups: g["lr"] = LR * min(1, max(part / 0.05, 0.02), (1 - part) / 0.2)
        l = loss(b); (l * scale).backward()
        for p in learn:
            if p.grad is not None: p.grad.div_(scale)
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(learn, 1.0)): opt.step(); avg = l.item() if avg is None else 0.98 * avg + 0.02 * l.item()
        else: scale, skipped = scale / 2, skipped + 1
        opt.zero_grad(set_to_none=True); step += 1; seen += len(b)
        if step % 200 == 0 or step == 5: say(DESIGN, f"step {step}, {seen} passages, loss {avg:.3f}, {(time.time() - start) / step:.2f} s/step, skipped {skipped}, memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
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
            total, pool_, lp_all = np.full((len(y), C), np.nan, np.float32), np.full((len(y), C), np.nan, np.float32), np.full((len(y), C, words), np.nan, np.float32)
            for b in batches(every, T.size + 3, np.ones(len(y), int), rng):
                r = read(T, b)
                if kind == "reader": total[b] = r.log_softmax(1).cpu().numpy(); continue
                lp, row, pooled = r; total[b] = net.verdict(lp, row, len(b)).log_softmax(1).cpu().numpy(); lp, first = lp.cpu().numpy().T, np.r_[0, np.cumsum(T.size[b])]
                if pooled is not None: pool_[b] = pooled.float().log_softmax(1).cpu().numpy()
                for k, i in enumerate(b): lp_all[i, :, :T.size[i]] = lp[:, first[k]:first[k + 1]]
            out["all"] = total
            if how.get("pooled"): out["pooled"] = pool_
            if kind == "shifts": out.update({"words " + name: lp_all[W[name]][:, F_] for name, F_ in study.COMPANY.items()})
    out["speed"] = (sum(map(len, W.values())) if kind == "names" else len(every)) / (time.time() - begin)  # passages per second; names: a passage counts once per company that reads it
    for name in study.COMPANY:
        out["rows " + name] = W[name]
        if "words " + name in out: a = out.pop("words " + name).astype(float); out["sum " + name] = np.nansum(a, 2); out["features " + name] = np.array([study.token_features(p[:, np.isfinite(p[0])]) for p in a])
    np.savez_compressed(env("OUT", "out.npz"), **out); say(DESIGN, f"finished: {step} steps, {seen} passages")


def report(run):
    """Every design as a judge between the models of one company, on the public system's own test-like draws."""
    S, done, best = study.Study(csv, G.find("e11b_oof_rows.csv")), sorted((d for d in DESIGNS if run.is_done(d)), key=lambda d: d != "reader"), {}; norm = study.norm
    print(f"\npublic system {S.P.score(S.P.lp):.4f}. Right when the company is known: the raw scores, then after a small head learned on other prompts")
    for d in done:
        z, cells = np.load(os.path.join(run.dir, d + ".npz")), []; kinds = [("", "all")] + ([(" (its reader part)", "pooled")] if "pooled" in z else [])
        for extra, key in kinds:
            judges, cells = [], []
            for name in ("claude", "gemini", "gpt"):
                F, rows = study.COMPANY[name], z["rows " + name]; own = np.isin(y[rows], F); words = "features " + name in z and not extra
                X, lam, raw = (z["features " + name], 0.03, z["sum " + name]) if words else ((lambda s: s - s.mean(1, keepdims=True))(z[key][rows][:, F]), 0.003, z[key][rows][:, F])
                H = S.judge(X, rows, F, lam); judges.append((F, H)); acc = lambda s: V.bacc(y[rows][own], np.array(F)[s[own].argmax(1)]); best[d + extra, name] = H; both = f", with the reader {acc(H[rows] + best['reader', name][rows]):.3f}" if ("reader", name) in best and d != "reader" else ""
                cells.append(f"{name} {acc(raw):.3f} {acc(H[rows]):.3f}{both}")
            full = f"all 18: {V.bacc(y[np.isfinite(z[key][:, 0])], z[key][np.isfinite(z[key][:, 0])].argmax(1)):.3f}, " if key in z else ""
            print(f"\n{d}{extra}: {int(z['seen'])} passages, reads {float(z['speed']):.1f} per second, {full}" + " | ".join(cells)); S.line("added to the public system", judges)


if DESIGN: train()
elif __name__ == "__main__":
    run, hours, lock = resumable.Run(), [], Lock(); from huggingface_hub import snapshot_download
    folder = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]); prepare(folder); gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "); todo = [d for d in DESIGNS if not run.is_done(d)]

    def work(g):
        while todo and time.time() + 60 * MINUTES + 3600 * max(hours, default=0.25) < run.deadline:
            d, t = todo.pop(0), time.time(); path = os.path.join(os.path.dirname(os.path.abspath(resumable.__file__)), "")
            e = dict(os.environ, PYTHONPATH=os.pathsep.join([path, os.environ.get("PYTHONPATH", "")]), CUDA_VISIBLE_DEVICES=str(g), NTL_DESIGN=d, NTL_FOLDER=folder, NTL_OUT=os.path.join(run.dir, d + ".npz"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            r = subprocess.run([sys.executable, "-u", "-c", "import train"], env=e, capture_output=True, text=True, encoding="utf-8", errors="replace"); hours.append((time.time() - t) / 3600 - MINUTES / 60)
            with lock: print(r.stdout[-6000:] if not r.returncode else f"{d} FAILED\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}", flush=True); run.mark_done(d if not r.returncode else d + " failed")
    list(ThreadPoolExecutor(gpus).map(work, range(gpus))); report(run)
    if all(run.is_done(d) or run.is_done(d + " failed") for d in DESIGNS): run.finish()
    else: print("[run] PAUSED: some designs are left for the next session", flush=True)

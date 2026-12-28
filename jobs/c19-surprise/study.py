"""What can be learned from the surprise of the words alone? Second half of the job, after train.py has read all passages.

A small network sees a passage as a row of words. Of every word it knows only the numbers that the language models gave it, or its
form (common words and punctuation as they are, other words cut to their ending), or both. It learns from pool passages only, so the
competition's passages and the newer public ones are a fair test. Then the usual two questions: how often is it right alone, and does
it add anything to strong systems?
"""
import glob, gzip, json, os, re, time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F

import groups as G
import resumable
import stack
import validate as V

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d)); C, GRID, PIECE = len(V.LABELS), np.array([25.0, 20.0, 20.0]), re.compile(r"\w+|[^\w\s]|\n+")
EPOCHS, WIDTH, LAYERS, SEEDS, LONG = env("EPOCHS", 12), env("WIDTH", 192), env("LAYERS", 3), env("SEEDS", 2), 400
norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)


def passages():
    """The table of all passages, read line by line, because the laptop has little memory."""
    with gzip.open(G.find("passages.jsonl.gz"), "rt", encoding="utf-8") as f: return pd.DataFrame([{k: r[k] for k in ("id", "part", "y", "text")} for r in map(json.loads, f)])


def collect(folder):
    """Every passage whose words all models have read: numbers (words x 3 per model), first word and number of words of each passage."""
    d, files = passages(), {}
    for f in glob.glob(os.path.join(folder, "*_*.npz")): name, a = os.path.basename(f)[:-4].rsplit("_", 1); files.setdefault(name, {})[int(a)] = f
    names = sorted(m for m in files if len(files[m]) == max(map(len, files.values()))) if not env("USE", "") else env("USE", "").split(","); starts = sorted(set.intersection(*(set(files[m]) for m in names))); X, n, rows = [], [], []
    for a in starts:
        z = [np.load(files[m][a]) for m in names]; assert all((q["n"] == z[0]["n"]).all() for q in z), "the models saw different words"
        X.append(np.concatenate([q["x"] for q in z], 1)); n.append(z[0]["n"]); rows.append(np.arange(a, a + len(z[0]["n"])))
    n = np.concatenate(n); return names, d.iloc[np.concatenate(rows)].reset_index(drop=True), np.concatenate(X), np.cumsum(n) - n, n


def forms(text, learn, size=1500):
    """A number for the form of every word. Common words are counted on the learning passages only."""
    number = {}; codes = [np.fromiter((number.setdefault(w, len(number)) for w in PIECE.findall(t)), np.int32) for t in text]; names = list(number)  # a number per word saves memory
    common = {names[i] for i in np.argsort(-np.bincount(np.concatenate([codes[i] for i in learn[::3]]), minlength=len(names)), kind="stable")[:500]}
    form = lambda w: w if w in common or not w[0].isalnum() else "#" if any(c.isdigit() for c in w) else ("^" if w[0].isupper() else "~") + w[-3:].lower()
    k = np.concatenate(codes); of, shapes = pd.factorize(np.array([form(w) for w in names], dtype=object)); count = np.bincount(of, np.bincount(k, minlength=len(names)), len(shapes)); rank = np.zeros(len(shapes), np.int16)
    best = np.argsort(-count, kind="stable")[:size - 1]; rank[best] = np.arange(1, len(best) + 1); return rank[of][k]


def summary(X, at, n):
    """Averages, spreads and quantiles of the numbers over a passage, and how much they change from word to word."""
    return np.array([np.r_[x.mean(0), x.std(0), np.percentile(x, [10, 25, 50, 75, 90], axis=0).ravel(), np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else 0 * x[0]] for x in (X[a:a + m] / 50 for a, m in zip(at, n))], np.float32)


class Net(nn.Module):
    def __init__(self, numbers, words):
        super().__init__(); w = WIDTH
        self.numbers, self.words = nn.Linear(numbers, w) if numbers else None, nn.Embedding(words, w) if words else None; self.place = nn.Embedding(LONG, w); nn.init.normal_(self.place.weight, std=0.02)
        self.near = nn.ModuleList(nn.Conv1d(w, w, 5, padding=2) for _ in range(2)); self.norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(2))
        self.far = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 6, 3 * w, 0.1, F.gelu, batch_first=True, norm_first=True), LAYERS, enable_nested_tensor=False); self.look = nn.Linear(w, 1); self.out = nn.Sequential(nn.LayerNorm(3 * w), nn.Dropout(0.2), nn.Linear(3 * w, C))

    def forward(self, x, f, mask):
        h = self.place(torch.arange(mask.shape[1], device=mask.device))[None] + (self.numbers(x) if self.numbers else 0) + (self.words(f) if self.words else 0); m = mask[..., None].float(); h = h * m
        for conv, ln in zip(self.near, self.norms): h = h + F.gelu(conv(ln(h).mT * m.mT).mT) * m
        h = self.far(h, src_key_padding_mask=~mask); a = self.look(h).masked_fill(~mask[..., None], -1e4).softmax(1)
        return self.out(torch.cat([(h * m).sum(1) / m.sum(1), (h * a).sum(1), h.masked_fill(~mask[..., None], -1e4).amax(1)], 1))


def batches(rows, n, size, rng=None):
    """Passages of similar length together."""
    rows = rows if rng is None else rng.permutation(rows); big = size * 50; out = [c[s:s + size] for a in range(0, len(rows), big) for c in [rows[a:a + big][np.argsort(n[rows[a:a + big]], kind="stable")]] for s in range(0, len(c), size)]
    return out if rng is None else [out[i] for i in rng.permutation(len(out))]


def learn(X, f, at, n, y, tr, stop, seed, say, use):
    """Returns log-probabilities of all passages, from the epoch that was best on the pool passages set aside."""
    torch.manual_seed(seed); rng, dev = np.random.default_rng(seed), "cuda" if torch.cuda.is_available() else "cpu"; half = dev == "cuda" and torch.cuda.get_device_properties(0).total_memory > 8e9  # small cards are slower in half precision
    net = Net(X.shape[1] if "numbers" in use else 0, 1500 if "forms" in use else 0).to(dev)
    mu, sd = X[::7].mean(0), X[::7].std(0) + 1e-6; x, w, first, long, t = torch.tensor(X, device=dev), torch.from_numpy(f.astype(np.int16)).to(dev), torch.tensor(at, device=dev), torch.from_numpy(np.minimum(n, LONG)).to(dev), torch.from_numpy(y).to(dev); mu, sd = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (mu, sd))

    def go(b):
        b = torch.from_numpy(b).to(dev); k = torch.arange(int(long[b].max()), device=dev)[None]; mask = k < long[b][:, None]; i = (first[b][:, None] + k).clamp(max=len(x) - 1)
        with torch.autocast("cuda", torch.float16, enabled=half): return net((x[i].float() - mu) / sd, w[i].long(), mask).float(), t[b]

    @torch.inference_mode()
    def judge(rows):
        net.eval(); out = np.zeros((len(rows), C), np.float32); back = {int(r): k for k, r in enumerate(rows)}
        for b in batches(rows, n, 128): out[[back[int(r)] for r in b]] = go(b)[0].log_softmax(-1).cpu().numpy()
        return out
    per = -(-len(tr) // 64); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02); plan, scaler = torch.optim.lr_scheduler.OneCycleLR(opt, 1.2e-3, EPOCHS * per + EPOCHS, pct_start=0.1), torch.amp.GradScaler(dev, enabled=half); best = (-9, None)
    for e in range(EPOCHS):
        net.train(); total = 0.0; torch.cuda.empty_cache()  # otherwise a small card fills up and Windows moves the rest to slow memory
        for b in batches(tr, n, 64, rng):
            s, z = go(b); loss = F.cross_entropy(s, z, label_smoothing=0.05); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); plan.step(); total += loss.item() * len(b)
        z = judge(stop); lp = float(z[np.arange(len(stop)), y[stop]].mean()); say(f"  seed {seed}, epoch {e + 1}: loss {total / len(tr):.3f}, set aside: log-probability {lp:.3f}, right {V.bacc(y[stop], z.argmax(1)):.4f}")
        if lp > best[0]: best = (lp, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        elif lp < best[0] - 0.05: break
    net.load_state_dict(best[1]); return judge(np.arange(len(n)))


def judge2(q, own, log_probs, say):
    """Newer public passages, on top of the four large public readers, which have never seen them. Only passages that are not in the pool."""
    r = pd.read_csv(G.find(log_probs), dtype={"id": str}); weight = dict.fromkeys(("phi4", "q14", "mistral", "gemma"), 0.25); large = {k: norm(d.set_index("id").loc[q["id"], V.LABELS].to_numpy(float)) for k, d in r.groupby("reader") if k in weight}; four = norm(sum(weight[k] * z for k, z in large.items()))
    y = q["y"].to_numpy(); here = np.isin(np.arange(C), y); among = lambda z: np.where(here, z, -np.inf); score = lambda z: V.bacc(y, among(z).argmax(1)); say(len(q), "newer passages,", len(large), f"large readers {score(four):.4f}")
    k = np.unique(q["prompt_id"].to_numpy(), return_inverse=True)[1]; w = np.random.default_rng(V.SEED).multinomial(k.max() + 1, np.ones(k.max() + 1) / (k.max() + 1), 1000); c = np.zeros((k.max() + 1, C)); np.add.at(c, (k, y), 1)
    for name, z in own.items():
        line = f"  {name:24s} alone {score(z):.4f} |"
        for s, i in ((.05, 0), (.1, 0), (.2, 0), (0, .1), (0, .2)):
            new = stack.mixed(four, z, s, i); d = np.zeros_like(c); np.add.at(d, (k, y), (among(new).argmax(1) == y) * 1.0 - (among(four).argmax(1) == y)); b = ((w @ d)[:, here] / np.maximum((w @ c)[:, here], 1e-9)).mean(1); line += f" {'share' if s else 'inside'} {s or i}: {(d.sum(0)[here] / c.sum(0)[here]).mean():+.4f} ({np.percentile(b, 5):+.4f} to {np.percentile(b, 95):+.4f})"
        say(line)


def main():
    torch.cuda.set_per_process_memory_fraction(0.8) if torch.cuda.is_available() else None
    folder = os.environ.get("NTL_READ") or os.environ.get("RUN_DIR") or "run"; t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True); names, d, X, at, n = collect(folder); y, part = d["y"].to_numpy(np.int64), d["part"].to_numpy(); rows = {p: np.flatnonzero(part == p) for p in pd.unique(part)}
    pool = np.concatenate([rows[p] for p in rows if p.startswith("pool")]); say("models:", names, "|", len(d), "passages,", len(pool), "to learn from,", len(X), "words"); f = forms(d["text"].tolist(), pool); own = {}; os.makedirs(os.path.join(folder, "answers"), exist_ok=True); show = lambda k: say(f"{k}: right among 18:", {p: round(V.bacc(y[r], own[k][r].argmax(1)), 4) for p, r in rows.items() if not p.startswith("pool")})
    s = summary(X, at, n); mu, sd = s[pool].mean(0), s[pool].std(0) + 1e-6; s = (s - mu) / sd; some = pool[:20000]; own["averages only"] = LogisticRegression(C=0.05, max_iter=300).fit(s[some], y[some]).predict_log_proba(s); np.save(os.path.join(folder, "answers", f"averages, {len(names)} models, {len(pool)} passages.npy"), own["averages only"]); show("averages only")
    for m, name in enumerate(names): c = [j for j in range(s.shape[1]) if (j % X.shape[1]) // 3 == m]; z = LogisticRegression(C=0.05, max_iter=200).fit(s[some][:, c], y[some]).predict(s[rows["competition"]][:, c]); say(f"  averages of {name} alone: {V.bacc(y[rows['competition']], z):.4f}")

    def once(name, work):  # a finished training is kept, so that the program can be started again
        p = os.path.join(folder, "answers", "seeds", name + ".npy"); os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p): np.save(p, work())
        return np.load(p)
    for what, use in (("surprise", ("numbers",)), ("forms", ("forms",)), ("surprise and forms", ("numbers", "forms"))):
        g = os.path.join(folder, "answers", f"{what}, {len(names)} models, {len(pool)} passages.npy")
        if not os.path.exists(g): np.save(g, norm(np.mean([once(f"{what}, {len(names)} models, {len(pool)} passages, seed {seed}", lambda: learn(X, f, at, n, y, pool, rows["set aside"], seed, say, use)) for seed in range(SEEDS)], 0)))
        own[what] = np.load(g).astype(float); show(what)
    P = stack.Public(G.find("e11b_oof_rows.csv"), os.path.join(resumable.data("name-that-llm"), "train.csv")); assert d["id"].to_numpy()[rows["competition"]].tolist() == V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))[0]
    for k, z in own.items(): P.table(k, z[rows["competition"]], (0.05, 0.1, 0.2))
    q = pd.read_csv(G.find("outside_passages.csv"), dtype={"id": str}); old = np.load(G.find("ntl-c12-unseen-texts/**/rows.npz")); assert old["id"].tolist() == q["id"].tolist() == d["id"].to_numpy()[rows["outside_passages"]].tolist()
    new = ~old["met"]; judge2(q.assign(y=q["model"].map(V.LABELS.index))[new], {k: z[rows["outside_passages"]][new] for k, z in own.items()}, "reader_log_probs.csv", say); say("done")


if __name__ == "__main__":
    main()

"""Reading groups: one to four answers to the same prompt, which a reader sees side by side.

The hidden test holds about one or two passages per prompt, so small groups are drawn most often.
Only numpy and pandas are used, so GPU and TPU trainers share this file.
"""
import glob, json, os
import numpy as np
import pandas as pd

import validate as V

SIZES = (0.35, 0.30, 0.175, 0.175)  # share of groups with 1, 2, 3 and 4 answers
TOGETHER = (0.1, 0.4, 0.25, 0.25)  # the same for passages with known neighbours when every passage is used once
C = len(V.LABELS)
WORDS = int(os.environ.get("NTL_WORDS", 16384))  # words that an imitator can make more or less likely for an author
LONGEST = 383  # word pieces of a passage that an imitator reads
EXTRA = int(os.environ.get("NTL_EXTRA", 0))  # 1: add the passages of jobs/e06-extra-data and leave out the weak sources
PLAN = os.environ.get("NTL_PLAN", "draw")  # draw: groups around randomly drawn first answers; round: every passage exactly once per round
WEIGHT = os.environ.get("NTL_WEIGHT", "w")  # how the first answers of groups are drawn: w (by the pool's own weights), root (softer) or uniform (each passage once before any comes twice)
MATES = os.environ.get("NTL_MATES", "any")  # w: the pool's weights also count when the other answers of a group are drawn
FULL = int(os.environ.get("NTL_FULL", 0))  # train only on prompts that at least so many of the 18 models answered: there the topic says nothing about the author
TWINS = float(os.environ.get("NTL_TWINS", 0))  # share of groups in which the second answer comes from the same company as the first, if there is one
WEAK = ("kilupy/ntl-claude-family-passages", "kilupy/ntl-18-model-corpus", "adurey/ntl-proxy-gen-20261031", "tongyuexiao/ntl-gemini-flash-37-38-collection")  # see jobs/c05-source-audit


def find(name):
    roots = [os.environ.get("RUN_DATA", ""), "/kaggle/input", "/content/data", "data"]
    return next(h for r in roots if r and os.path.isdir(r) for h in sorted(glob.glob(f"{r}/**/{name}", recursive=True)))


def read_pool(near=0.2):
    """Open Pool rows that are safe to train on: nothing about the topic of a training prompt."""
    p = pd.read_parquet(find("ntl_open_pool.parquet"), columns=["id", "text", "model", "w", "n_words", "prompt_canon", "source_dataset"])
    sim = pd.read_parquet(find("overlap.parquet"))
    assert (sim["id"].to_numpy() == p["id"].to_numpy()).all(), "audit file does not match this pool version"
    p = p[(sim["sim"].to_numpy() < near) & p["n_words"].between(30, 300).to_numpy() & p["model"].isin(V.LABELS).to_numpy()]
    if EXTRA:
        p = pd.concat([p[~p["source_dataset"].isin(WEAK) & ~p["id"].isin(pd.read_csv(find("replaced.csv"))["id"])], pd.read_parquet(find("extra.parquet"), columns=list(p.columns))], ignore_index=True)
    return p


def shares(source, y, weight=None):
    """Log share of every model among the training passages of each source, one row per source.

    Added to the scores while training, it accounts for what the source alone gives away. A source that holds only one
    of two siblings then teaches nothing about the difference between them.
    """
    n = np.full((source.max() + 1, C), 1 / C); np.add.at(n, (source, y), 1.0 if weight is None else weight)
    return np.log(n / n.sum(1, keepdims=True)).astype(np.float32)


class Pool:
    """Pool rows with their prompt groups. Whole prompts are set aside for pacing, so the pacing score cannot profit from a familiar topic."""

    def __init__(self, near=0.2, hold_rows=3000, biggest=60, seed=8):
        p = read_pool(near); self.text, self.y = p["text"].to_numpy(), p["model"].map(V.LABELS.index).to_numpy()
        self.w, self.source = p["w"].clip(0.05, 5).to_numpy(np.float64), pd.factorize(p["source_dataset"].astype(str))[0]
        self.draw = {"w": self.w, "root": np.sqrt(self.w), "uniform": None}[WEIGHT]
        g = pd.factorize(p["prompt_canon"])[0]; size = np.bincount(g)[g]
        self.group = np.where((size > 1) & (size <= biggest), g, -1)  # one huge "prompt" is really a pile of unknown ones
        o = np.argsort(self.group, kind="stable"); ids, start = np.unique(self.group[o], return_index=True)
        self.members = {int(k): m for k, m in zip(ids, np.split(o, start[1:])) if k >= 0}
        rng, held, n = np.random.default_rng(seed), [], 0
        for k in rng.permutation(np.array(sorted(self.members))):
            held.append(self.members[int(k)]); n += len(held[-1])
            if n >= hold_rows:
                break
        self.free = np.ones(len(self.y), bool); self.free[np.concatenate(held)] = False
        self.hold = [s for m in held for s in split(m, self.y, rng)]
        if FULL: self.free &= (self.group >= 0) & (np.bincount(np.unique(g * C + self.y) // C, minlength=g.max() + 1)[g] >= FULL); print(f"complete prompts only: {self.free.sum()} rows in {len(np.unique(g[self.free]))} prompts", flush=True)
        print(f"pool: {len(p)} usable rows, {int((self.group >= 0).sum())} of them in {len(self.members)} prompt groups, {n} rows set aside", flush=True)

    def plan(self, n, seed):
        """About n groups. Their first members are balanced over the 18 models; the others answer the same prompt."""
        if PLAN == "round": return self.rounds(n, seed)
        rng, own, first = np.random.default_rng(seed), np.random.default_rng([seed, 1]), []  # own: the options must not disturb the other draws
        for c in range(C):
            i = np.flatnonzero((self.y == c) & self.free); m = n // C
            if self.draw is None: first.append(np.concatenate([rng.permutation(i) for _ in range(-(-m // len(i)))])[:m])
            else: first.append(rng.choice(i, m, replace=len(i) < m, p=self.draw[i] / self.draw[i].sum()))
        first = rng.permutation(np.concatenate(first)); rare = 1 / np.bincount(self.y, minlength=C)
        k, out = rng.choice(4, len(first), p=SIZES) + 1, []
        for i, size in zip(first, k):
            s = [int(i)]
            if size > 1 and self.group[i] >= 0:
                m = self.members[int(self.group[i])]; key = rng.random(len(m)) ** (1 / (rare[self.y[m]] * 1e4)); used = {int(self.y[i])}
                order = m[np.argsort(-key if MATES == "any" else -(key ** (1 / self.w[m])))]
                if TWINS and own.random() < TWINS:
                    twin = (V.FAMILY[self.y[order]] == V.FAMILY[self.y[i]]) & (self.y[order] != self.y[i])
                    order = np.r_[order[twin][:1], order]  # met a second time, the twin is skipped like every repeated author
                for j in order:
                    if len(s) == size:
                        break
                    if int(self.y[j]) not in used:
                        s.append(int(j)); used.add(int(self.y[j]))
            out.append(rng.permutation(s))
        return out

    def rounds(self, n, seed):
        """n groups in which every passage comes once before any comes twice. The loss weights of class_weights() balance the models.
        Passages without known neighbours are read alone, so the others are mostly read together."""
        rng, alone, out = np.random.default_rng([seed, 2]), [np.array([i]) for i in np.flatnonzero(self.free & (self.group < 0))], []
        while len(out) < n:
            g = alone + [s for m in self.members.values() if self.free[m[0]] for s in split(m, self.y, rng, sizes=TOGETHER)]; out += [g[j] for j in rng.permutation(len(g))]
        return out[:n]

    def shares(self, plan, cw):
        """Log share of every model in each source, counted the way the loss weights the passages of this plan."""
        rows = np.concatenate(plan); n = np.zeros(self.source.max() + 1, int)  # sources that this plan never draws keep a row of the table
        return shares(np.r_[self.source[rows], np.arange(len(n))], np.r_[self.y[rows], n], np.r_[cw[self.y[rows]], np.zeros(len(n))])


def split(rows, y, rng, size=None, sizes=SIZES):
    """Cut the answers to one prompt into groups with different authors. size=None draws the size like in training."""
    rest, out = list(rng.permutation(rows)), []
    while rest:
        k, s, later = size or int(rng.choice(4, p=sizes)) + 1, [], []
        for i in rest:
            if len(s) < k and all(y[i] != y[j] for j in s): s.append(int(i))
            else: later.append(i)
        out.append(np.array(s)); rest = later
    return out


def split_all(rows, y, prompts, seed, size=None):
    rng = np.random.default_rng(seed); rows = np.asarray(rows)
    return [s for p in sorted(set(prompts[rows])) for s in split(rows[prompts[rows] == p], y, rng, size)]


def crops(X, y, plan, least, rng):
    """Every reading of a passage gets its own random part, at least `least` of the passage. Half of the parts begin where the passage begins.
    Returns the parts as passages of their own: word pieces, authors and the plan with the new row numbers."""
    parts, authors, out = [], [], []
    for s in plan:
        out.append(np.arange(len(parts), len(parts) + len(s)))
        for i in s:
            n = len(X[i]); m = max(min(n, 48), int(round(n * rng.uniform(least, 1)))); a = int(rng.integers(0, n - m + 1)) if rng.random() < 0.5 else 0; parts.append(X[i][a:a + m]); authors.append(y[i])
    return parts, np.array(authors), out


def class_weights(plan, y):
    """Companions upset the balance of the classes; these loss weights restore it."""
    n = np.bincount(y[np.concatenate(plan)], minlength=C).astype(float)
    w = n.sum() / np.maximum(n, 1) / C
    return np.clip(w / w.mean(), 0.2, 5).astype(np.float32)


def steps(epochs, length, tokens, parts, rng, room=None):
    """epochs: one list of groups per epoch. Returns steps, each with `parts` batches of at most `tokens` padded tokens.
    room: instead of the token limit, a function that says how many groups of a given length fit in one batch."""
    out, room = [], room or (lambda longest: tokens // longest)
    for plan in epochs:
        n = np.array([length(s) for s in plan]); micro = []
        o = rng.permutation(len(plan))
        for a in range(0, len(o), 6000):
            batch, longest = [], 0
            for i in o[a:a + 6000][np.argsort(n[o[a:a + 6000]], kind="stable")]:
                if batch and len(batch) + 1 > room(max(longest, n[i])):
                    micro.append(batch); batch, longest = [], 0
                batch.append(plan[i]); longest = max(longest, n[i])
            micro.append(batch)
        ep = [micro[a:a + parts] for a in range(0, len(micro), parts)]
        out += [ep[j] for j in rng.permutation(len(ep))]
    return out


def habits(ids, start, y, w, words=WORDS, trust=50_000):
    """The most common words, and how much more often every author uses each of them than the authors on average (as a log ratio)."""
    size = np.diff(start); n = np.stack([np.bincount(ids, np.repeat(np.where(y == c, w, 0), size), int(ids.max()) + 1) for c in range(C)]); p = (n / n.sum(1, keepdims=True)).mean(0)
    common = np.sort(np.argsort(-p, kind="stable")[:words]); n, p = n[:, common], p[common] + 1e-9
    return common, np.log((n + trust * p) / (n.sum(1, keepdims=True) + trust * p.sum())) - np.log(p / p.sum())


def tokenizer(folder):
    from transformers import AutoTokenizer
    try: return AutoTokenizer.from_pretrained(folder)
    except Exception as x:  # an older library does not know the newest kinds of tokenizers, but it can read their file
        from transformers import PreTrainedTokenizerFast
        print("the tokenizer is read directly from its file:", str(x)[:150], flush=True); c = json.load(open(os.path.join(folder, "tokenizer_config.json")))
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"), eos_token=c["eos_token"])


def tokenise(tok, texts, maxlen=384):
    return [np.array(x, np.int32) for x in tok(list(texts), truncation=True, max_length=maxlen, add_special_tokens=False)["input_ids"]]


class Layout:
    """Turns groups into padded arrays: "[1] first answer <end>[2] second answer <end>"."""

    def __init__(self, tok):
        self.tags = [np.array(tok(f"[{j + 1}] ", add_special_tokens=False)["input_ids"], np.int32) for j in range(4)]
        self.end, self.extra = tok.convert_tokens_to_ids("<|endoftext|>") if "<|endoftext|>" in tok.get_vocab() else tok.eos_token_id, len(self.tags[0]) + 1

    def length(self, X):
        return lambda s: sum(len(X[i]) for i in s) + self.extra * len(s)

    def arrays(self, X, batch):
        """ids, mask, seg (which passage a token belongs to, from 1; 0 for none), last (flat position of each end token), grp, rows."""
        T = max(self.length(X)(s) for s in batch)
        ids, mask, seg = np.full((len(batch), T), self.end, np.int64), np.zeros((len(batch), T), bool), np.zeros((len(batch), T), np.int64)
        last, grp, rows = [], [], []
        for b, s in enumerate(batch):
            t = 0
            for j, i in enumerate(s):
                tag = self.tags[j]; ids[b, t:t + len(tag)] = tag; t += len(tag)
                ids[b, t:t + len(X[i])] = X[i]; rows.append(int(i)); grp.append(b); seg[b, t:t + len(X[i])] = len(rows); t += len(X[i])
                last.append(b * T + t); t += 1
            mask[b, :t] = True
        return ids, mask, seg, np.array(last), np.array(grp), np.array(rows)

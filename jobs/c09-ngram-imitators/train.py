"""Classic imitators: how often does every author let one letter or word follow the others?

For every author a table is built from the whole public pool: after these few letters (or words), what comes next, and how
often? A passage then gets a probability under every author. No neural network is involved, so all of the pool can be used.
Three views of a text:

letters   the plain characters, up to 7 in a row
words     words and punctuation marks, up to 4 in a row
style     only common words and punctuation are kept, other words shrink to their form ("~ing"), up to 6 in a row;
          what a passage is about disappears

What counts is how much more often an author does something than expected if everybody wrote alike. Rare combinations are
trusted little: every table leans on the one with a shorter memory. How much it leans is chosen on pool passages that were
set aside. Only combinations that occur in the judged passages are counted.
"""
import os, re, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import pandas as pd

import groups as G
import resumable
import study
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
ORDERS, LEAN, C, CPUS = {"letters": 7, "words": 4, "style": 6}, (1, 3, 10, 30, 100), len(V.LABELS), int(os.environ.get("NTL_CPUS", os.cpu_count()))
csv, OOF, PIECE, START = os.path.join(resumable.data("name-that-llm"), "train.csv"), G.find("e11b_oof_rows.csv"), re.compile(r"\w+|[^\w\s]"), np.uint64(0x9E3779B97F4A7C15)


def scramble(x):
    """A well-mixed 64-bit number for every code."""
    x = np.asarray(x, np.uint64) + START; x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return x ^ (x >> np.uint64(31))


def form(w):
    if w in COMMON or not w[0].isalnum(): return w
    return "#" if any(ch.isdigit() for ch in w) else ("^" if w[0].isupper() else "~") + w[-3:].lower()


def codes(job):
    """One 64-bit code per letter or word, and the length of every passage."""
    global COMMON
    view, texts, COMMON = job
    if view == "letters": return scramble(np.frombuffer("".join(texts).encode("utf-32-le"), np.uint32)), np.array([len(t) for t in texts])
    parts = [PIECE.findall(t) for t in texts]; k, names = pd.factorize(np.array([w for p in parts for w in p], dtype=object))
    return pd.util.hash_array(np.array([form(w) for w in names] if view == "style" else names, dtype=object), categorize=False)[k], np.array([len(p) for p in parts])


def read(view, texts, common, threads):
    """All passages in a row, each after a run of start marks as long as the memory. Returns the codes and the places of real letters or words."""
    out = list(threads.map(codes, [(view, texts[a:a + 5000], common) for a in range(0, len(texts), 5000)])); x, n, K = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]), ORDERS[view]
    at = np.arange(len(x)) + np.repeat(K * np.arange(1, len(n) + 1), n); full = np.full(len(x) + K * len(n), START); full[at] = x; return full, at, np.repeat(np.arange(len(n), dtype=np.int32), n)


def chains(full, at, k):
    """A code for the last k letters or words up to each place."""
    h = np.zeros(len(at), np.uint64)
    for j in range(k): h = h * np.uint64(0x100000001B3) + full[at - (k - 1) + j]
    return scramble(h)


def count(keys, full, at, who, w, k, back):
    """How often every author uses the chains in keys (sorted). back=1: chains that end one place earlier, so the memory without what follows."""
    small, out = np.zeros(1 << 26, bool), np.zeros(C * len(keys)); small[keys >> np.uint64(38)] = True
    for a in range(0, len(at), 8_000_000):
        p = at[a:a + 8_000_000]; h = chains(full, p - back, k); maybe = np.flatnonzero(small[h >> np.uint64(38)]); h = h[maybe]; i = np.minimum(np.searchsorted(keys, h), len(keys) - 1); hit = keys[i] == h; r = who[a + maybe[hit]]
        out += np.bincount(YP[r] * len(keys) + i[hit], w[r], C * len(keys))
    return out.reshape(C, -1).astype(np.float32)


def tables(view, pool, judged):
    """For every memory length: how often each author continued the judged passages' chains the same way, and how often it had the chance.
    Every different chain is kept once, with the number of the chain at each place."""
    (full, at, who), (jf, ja, _) = pool, judged

    def one(k):
        res = []
        for back, m in ((0, k), (1, k - 1)):
            if m == 0: res += [np.bincount(YP[who], W[who], C)[:, None].astype(np.float32), np.zeros(len(ja), np.int32)]; continue
            keys, inv = np.unique(chains(jf, ja - back, m), return_inverse=True); res += [count(keys, full, at, who, W, m, back), inv.astype(np.int32)]
        say(view, "memory", k, "counted"); return res
    with ThreadPoolExecutor(min(CPUS, 4)) as t: return list(t.map(one, range(1, ORDERS[view] + 1)))


def judge(T, lean, row, n):
    """How much better every author explains a passage than all authors together (sum of log ratios); one column per memory length."""
    total = np.zeros((n, C, len(T)))
    for a in range(0, len(row), 300_000):
        b, every, ratio = slice(a, a + 300_000), None, 1.0
        for k, (hits, i, chances, j) in enumerate(T):
            hit, chance = hits[:, i[b]], chances[:, j[b]]; N, M = hit.sum(0), chance.sum(0); every = (N + 0.1) / (M + 100) if every is None else (N + lean * every) / (M + lean)
            ratio = (hit + lean * ratio) / (chance * every + lean); g = np.log(ratio)
            for c in range(C): total[:, c, k] += np.bincount(row[b], g[c], n)
    return total


def report(S, y, prompts, size):
    """S: view -> passages x 18 x memory lengths."""
    st = study.Study(csv, OOF); norm, per = study.norm, np.sqrt(size)[:, None]; print(f"\npublic system {st.P.score(st.P.lp):.4f}"); D = {}
    print("right among all 18 by memory length:", {v: [round(V.bacc(y, s[:, :, k].argmax(1)), 3) for k in range(s.shape[2])] for v, s in S.items()})
    for v, s in S.items(): D[v] = s[:, :, -1] / per
    X = np.hstack(list(D.values())); every = np.arange(len(y)); H = st.judge(X, every, list(range(C)), 0.01); print(f"all three views, one small head learned on other prompts: {V.bacc(y, H.argmax(1)):.4f} among all 18"); st.P.table("the head on all three views", H)
    for name in ("claude", "gemini", "gpt"):
        F = study.COMPANY[name]; own = np.isin(y, F); cells = {v: V.bacc(y[own], np.array(F)[d[own][:, F].argmax(1)]) for v, d in D.items()}
        J = st.judge(np.hstack([(lambda z: z - z.mean(1, keepdims=True))(d[:, F]) for d in D.values()]), every, F, 0.01); print(f"{name}: right when the company is known", {v: round(c, 3) for v, c in cells.items()}, f"all views {V.bacc(y[own], np.array(F)[J[own].argmax(1)]):.3f}"); st.line("all views, inside the company", [(F, J)])
    np.savez_compressed(os.path.join(run.dir, "ngram_scores.npz"), head=H, **{v: s for v, s in S.items()})


if __name__ == "__main__":
    _, text, y, prompts = V.load(csv); pool = G.Pool(hold_rows=int(os.environ.get("NTL_HOLD", 4000))); hold = np.flatnonzero(~pool.free); use = np.flatnonzero(pool.free); YP, W = pool.y[use], pool.w[use]
    ptext, judged, yh, S = list(pool.text[use]), list(text) + list(pool.text[hold]), pool.y[hold], {}; n = len(judged); size = np.array([len(PIECE.findall(t)) for t in text])
    words = pd.Series([w for t in ptext[:: max(1, len(ptext) // 40000)] for w in PIECE.findall(t)]).value_counts(); common = frozenset(words.index[:500]); say(len(use), "pool passages,", len(hold), "set aside")
    for view in ORDERS:
        f = os.path.join(run.dir, view + ".npz")
        if not run.is_done(view):
            with ProcessPoolExecutor(CPUS) as procs: P, J = read(view, ptext, common, procs), read(view, judged, common, procs)
            say(view, f"{len(P[1]) / 1e6:.0f} million pieces"); T = tables(view, P, J); best = None
            for lean in LEAN:
                s = judge(T, lean, J[2], n); a = V.bacc(yh, s[len(text):, :, -1].argmax(1)); say(view, "leaning", lean, f"right on {a:.4f} of the pool passages set aside")
                if best is None or a > best[0]: best = (a, lean, s[:len(text)])
            np.savez_compressed(f, s=best[2].astype(np.float32), lean=best[1]); del P, J, T; run.mark_done(view)
        S[view] = np.load(f)["s"].astype(float)
    report(S, y, prompts, size); run.finish()

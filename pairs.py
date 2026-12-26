"""Which answers share a prompt? A small model looks at every likely pair of texts and gives a probability; then groups are formed.

A pair model on several similarities is siemmebrahtu's idea, and the features and settings here follow their notebook closely:
https://www.kaggle.com/code/siemmebrahtu/name-that-llm-which-answers-share-a-prompt (Apache 2.0)
New here: features about the form of a text, any choice of embeddings, and a score for groups in terms of what a reader gains.
"""
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

WORDS = {"word": dict(max_df=.05, stop_words="english"), "phrase": dict(min_df=2, max_df=.03, stop_words="english", ngram_range=(1, 2)),
         "letter": dict(analyzer="char_wb", ngram_range=(4, 5), min_df=2, max_df=.05, max_features=200000)}
PER_VIEW = 7  # features per view
unit = lambda e: e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def views(texts, embeddings):
    """How alike every two texts are, seen in several ways: words, phrases, letters, topics, and every embedding as it is and centred."""
    out = {}
    for name, how in WORDS.items():
        x = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, **how).fit_transform(texts); out[name] = (x @ x.T).toarray().astype(np.float32)
    x = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, min_df=2, max_df=.05, stop_words="english").fit_transform(texts)
    z = unit(TruncatedSVD(min(200, x.shape[1] - 1), random_state=0).fit_transform(x)).astype(np.float32); out["topic"] = z @ z.T
    for name, e in embeddings.items():
        e = np.asarray(e, np.float32); c = unit(e - e.mean(0)); out[name], out[name + " centred"] = e @ e.T, c @ c.T
    for s in out.values(): np.fill_diagonal(s, -9)
    return out


def likely(S, k=12):
    """Pairs worth a look: for every text its k nearest neighbours in every view."""
    n, found = len(next(iter(S.values()))), []
    for s in S.values():
        j = np.argpartition(-s, min(k, n - 1) - 1, 1)[:, :k]; i = np.repeat(np.arange(n), j.shape[1]); j = j.ravel(); found.append(np.minimum(i, j) * n + np.maximum(i, j))
    found = np.unique(np.concatenate(found)); return np.stack([found // n, found % n], 1)


def describe(S, pairs):
    """PER_VIEW features of every pair in every view: how alike the two are, how many texts are closer to either of them, and how this compares with their nearest neighbours."""
    i, j = pairs.T; out = []
    for s in S.values():
        v, best = s[i, j], -np.sort(np.partition(-s, 5, 1)[:, :6], 1)  # best: the six nearest neighbours of every text, nearest first
        closer = lambda a: np.concatenate([(s[a[q:q + 4000]] > v[q:q + 4000, None]).sum(1) for q in range(0, len(a), 4000)]); ci, cj = closer(i), closer(j); ri, rj = v / (best[i, 0] + 1e-6), v / (best[j, 0] + 1e-6)
        out += [v, np.minimum(ci, cj), np.maximum(ci, cj), np.minimum(ri, rj), np.maximum(ri, rj), v - (best[i, 3] + best[j, 3]) / 2, np.minimum(best[i, 0], best[j, 0])]
    return np.stack(out, 1).astype(np.float32)


def form(texts):
    """What a prompt may have asked for beyond its topic: length, sentences, who speaks, questions, numbers, dialogue, tense."""
    rows = []
    for t in texts:
        w = re.findall(r"[a-z']+", t.lower()); n, s = max(1, len(w)), max(1, len(re.findall(r"[.!?]+(?:\s|$)", t))); share = lambda *k: sum(x in k for x in w) / n
        rows.append([np.log(n), np.log(n / s), share("i", "my", "me", "i'm", "i've"), share("you", "your", "you're"), share("we", "our", "us"), share("he", "she", "his", "her", "him", "hers"),
                     t.count("?") / s, sum(c.isdigit() for c in t) / len(t), (t.count('"') + t.count("\u201c")) / s, share("was", "were", "had", "did")])
    return np.array(rows, np.float32)


def differ(shape, pairs):
    i, j = pairs.T; return np.concatenate([np.abs(shape[i] - shape[j]), np.minimum(shape[i], shape[j])], 1)


def learn(X, y, seed=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, min_samples_leaf=60, l2_regularization=5, random_state=seed).fit(X, y)


def table(p, pairs, n):
    """Probabilities of pairs as a square table; pairs that are not even likely get 0."""
    out = np.zeros((n, n), np.float32); out[pairs[:, 0], pairs[:, 1]] = out[pairs[:, 1], pairs[:, 0]] = p; return out


def joins(S, lowest, cap=18):
    """Average-link clustering as in grouping.link, but it notes how alike the two sides of every join were. So one pass serves all cut-offs from `lowest` up."""
    n = len(S); S = np.array(S, np.float32); np.fill_diagonal(S, -np.inf); size, near, best, out = np.ones(n), S.argmax(1), S.max(1), []
    while True:
        i = int(best.argmax()); j = int(near[i])
        if best[i] < lowest: return out
        if size[i] + size[j] > cap: S[i, j] = S[j, i] = -np.inf
        else:
            out.append((float(best[i]), i, j)); row = (S[i] * size[i] + S[j] * size[j]) / (size[i] + size[j]); S[i], S[:, i] = row, row; S[i, i] = -np.inf
            S[j], S[:, j] = -np.inf, -np.inf; size[i] += size[j]; near[j], best[j] = 0, -np.inf
            for k in np.flatnonzero(near == j): near[k], best[k] = S[k].argmax(), S[k].max()
            up = S[i] > best; near[up], best[up] = i, S[i][up]
        for k in {i, j} | set(np.flatnonzero(near == i).tolist()): near[k], best[k] = S[k].argmax(), S[k].max()


def cut(history, n, level):
    """Group numbers of n texts when only joins at or above this level count."""
    members, out = {i: [i] for i in range(n)}, np.empty(n, int)
    for v, i, j in history:
        if v < level: break
        members[i] += members.pop(j)
    for g, m in enumerate(members.values()): out[m] = g
    return out


# What companions are worth to my first reader, in points of balanced accuracy (jobs/r01-reader-qwen3-4b, jobs/c11-borrowed-companions):
RIGHT, WRONG = np.array([0, 4.6, 6.2, 7.4]), np.array([0, 2.2, 4.1, 4.6])  # none, one, two, three or more


def points(guess, truth, rows=None):
    """Mean gain of a reader from these groups over reading every text alone. Companions from the same prompt help, others do harm."""
    _, pair, together = np.unique(np.stack([guess, truth]), axis=1, return_inverse=True, return_counts=True); together = together[pair.ravel()]; size = np.bincount(guess)[guess]
    p = RIGHT[np.minimum(together - 1, 3)] - WRONG[np.minimum(size - together, 3)]; return float(p.mean() if rows is None else p[rows].mean())


def distinct(lp, pairs, p, rounds=25):
    """The answers to one prompt all come from different authors. lp: log-probabilities, texts x authors. pairs, p: two texts share a prompt with this probability.
    Every text tells its likely companions what it thinks it is, without counting what they told it, and they become a little less likely to be the same (belief propagation)."""
    norm = lambda a: a - np.logaddexp.reduce(a, 1, keepdims=True); lp = norm(np.asarray(lp, np.float64)); n = len(pairs)
    if not n: return lp
    a, b = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]; back, q = np.r_[np.arange(n, 2 * n), np.arange(n)], np.minimum(np.r_[p, p], 1 - 1e-6)[:, None]; told = np.zeros((2 * n, lp.shape[1]))  # what a tells b
    for _ in range(rounds):
        full = lp.copy(); np.add.at(full, b, told); told = (told + np.log1p(-q * np.exp(norm(full[a] - told[back])))) / 2
    full = lp.copy(); np.add.at(full, b, told); return norm(full)

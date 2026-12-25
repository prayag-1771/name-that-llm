"""Guess which passages answer the same prompt, from the text alone. The hidden test does not say."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def topic_vectors(texts, background=()):
    """Unit vectors of topic words. `background` texts only make the word weights more reliable."""
    tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b", min_df=2, sublinear_tf=True, dtype=np.float32)
    tv.fit(list(texts) + list(background))
    return tv.transform(texts)


def link(S, threshold, cap=4):
    """Average-link clustering: join the closest pair of groups first, while similarity stays above the threshold."""
    n = len(S); S = S.astype(np.float32).copy(); np.fill_diagonal(S, -np.inf)
    size, near, best, members = np.ones(n), S.argmax(1), S.max(1), {i: [i] for i in range(n)}
    while True:
        i = int(best.argmax()); j = int(near[i])
        if best[i] < threshold:
            break
        if size[i] + size[j] > cap:
            S[i, j] = S[j, i] = -np.inf
        else:
            row = (S[i] * size[i] + S[j] * size[j]) / (size[i] + size[j]); S[i], S[:, i] = row, row; S[i, i] = -np.inf
            S[j], S[:, j] = -np.inf, -np.inf; size[i] += size[j]; members[i] += members.pop(j); near[j], best[j] = 0, -np.inf
            for k in np.flatnonzero(near == j): near[k], best[k] = S[k].argmax(), S[k].max()
            up = S[i] > best; near[up], best[up] = i, S[i][up]
        for k in {i, j} | set(np.flatnonzero(near == i).tolist()):
            near[k], best[k] = S[k].argmax(), S[k].max()
    out = np.empty(n, int)
    for g, m in enumerate(members.values()): out[m] = g
    return out


def quality(guess, truth):
    """Share of same-prompt pairs found, share of joined pairs that are right, share of passages whose whole group is right."""
    a, b = guess[:, None] == guess[None], truth[:, None] == truth[None]
    up = np.triu(np.ones_like(a), 1).astype(bool); hit = (a & b & up).sum()
    return {"found": round(float(hit / max(1, (b & up).sum())), 4), "right": round(float(hit / max(1, (a & up).sum())), 4), "whole group right": round(float((a == b).all(1).mean()), 4)}

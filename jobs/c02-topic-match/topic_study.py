"""How much do labelled texts about the same topic help? Works on features, so it runs in minutes on a CPU.

F, L, y, topic: features, stage-1 log-probabilities, author and closest training prompt of the pool rows
Q, M, z, prompt: the same for the training passages, which are only used for scoring
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

import validate as V

C = len(V.LABELS)
logsoft = lambda a: a - np.logaddexp.reduce(a, 1, keepdims=True)


def head(X, y, Z, c=0.003):
    m, s = X.mean(0), X.std(0) + 1e-6
    fit = LogisticRegression(C=c, max_iter=300, class_weight="balanced").fit((X - m) / s, y)
    out = np.full((len(Z), C), -20.0); out[:, fit.classes_] = fit.predict_log_proba((Z - m) / s)
    return out


def crossover(F, L, y, topic, Q, M, z, prompt, seeds=4):
    """The same number of new texts, once about the topics being judged and once about other topics."""
    X, Z, names, res = np.hstack([F, L]), np.hstack([Q, M]), np.array(sorted(set(prompt))), {"same topics": [], "other topics": []}
    same, other = np.zeros((len(z), C)), np.zeros((len(z), C))
    for s in range(seeds):
        half = np.random.default_rng(s).permutation(len(names)) % 2; side = dict(zip(names, half))
        a, b = np.array([side.get(t, -1) for t in topic]), np.array([side[p] for p in prompt])
        n = min((a == 0).sum(), (a == 1).sum()); P = []
        for h in (0, 1):
            i = np.random.default_rng(100 + s).permutation(np.flatnonzero(a == h))[:n]; P.append(head(X[i], y[i], Z))
        x = np.where((b == 0)[:, None], P[0], P[1]); o = np.where((b == 0)[:, None], P[1], P[0]); same += x / seeds; other += o / seeds
        res["same topics"].append(V.bacc(z, x.argmax(1))); res["other topics"].append(V.bacc(z, o.argmax(1)))
    print("stage 1 alone", round(V.bacc(z, M.argmax(1)), 4), {k: np.round(v, 4).tolist() for k, v in res.items()}, flush=True)
    for w in (0.5, 1.0, 2.0):
        print(f"stage 1 + {w} x new head:", {k: round(V.bacc(z, (M + w * p).argmax(1)), 4) for k, p in (("same topics", same), ("other topics", other))}, flush=True)
    print("same against other topics:", V.compare(z, same, other, prompt), flush=True)
    return same, other


def local(F, y, topic, Q, z, prompt, dims=128):
    """Class centres of the whole pool, moved towards the centres of the reference texts on the same topic."""
    m = F.mean(0); U, S, W = np.linalg.svd((F - m)[np.random.default_rng(0).permutation(len(F))[:12000]], full_matrices=False)
    A, B = (F - m) @ W[:dims].T, (Q - m) @ W[:dims].T
    centre = np.stack([A[y == c].mean(0) for c in range(C)]); names = {t: k for k, t in enumerate(sorted(set(prompt)))}
    t = np.array([names.get(k, -1) for k in topic]); q = np.array([names[k] for k in prompt])
    R = A - centre[y]; shift, n = np.zeros((len(names), dims)), np.zeros(len(names)); extra, nc = np.zeros((len(names), C, dims)), np.zeros((len(names), C))
    for k in range(len(names)):
        i = np.flatnonzero(t == k); n[k] = len(i)
        if len(i): shift[k] = R[i].mean(0)
        for c in range(C):
            j = i[y[i] == c]; nc[k, c] = len(j)
            if len(j): extra[k, c] = (R[j] - shift[k]).mean(0)
    E = R - np.where((t >= 0)[:, None], shift[t], 0); cov = np.cov(E.T) + 1e-3 * np.trace(np.cov(E.T)) / dims * np.eye(dims); P = np.linalg.inv(cov)
    out = {}
    for name, ka, kb in (("no topic help", None, None), ("topic average removed", 10, None), ("topic average and own centres", 10, 20), ("the same, trusting them more", 10, 5)):
        mu = np.repeat(centre[None], len(names), 0)
        if ka is not None: mu = mu + (n / (n + ka))[:, None, None] * shift[:, None]
        if kb is not None: mu = mu + (nc / (nc + kb))[..., None] * extra
        D = B[:, None] - mu[q]; out[name] = logsoft(-0.5 * np.einsum("ncd,de,nce->nc", D, P, D))
    print("references per topic:", np.percentile(n, [0, 10, 50, 90, 100]).round().tolist(), flush=True)
    return out


def study(F, L, y, topic, Q, M, z, prompt):
    same, other = crossover(F, L, y, topic, Q, M, z, prompt)
    res = local(F, y, topic, Q, z, prompt); base = res["no topic help"]
    for k, p in res.items():
        print(f"class centres, {k}: {V.bacc(z, p.argmax(1)):.4f}, with stage 1:", {w: round(V.bacc(z, (M + w * p).argmax(1)), 4) for w in (0.3, 1.0)}, V.compare(z, p, base, prompt) if p is not base else "", flush=True)
    return {"same": same, "other": other, **{k.replace(" ", "_").replace(",", ""): v for k, v in res.items()}}

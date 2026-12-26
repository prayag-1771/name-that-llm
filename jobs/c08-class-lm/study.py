"""What do imitation models add to the strongest public system?

A small head turns what an imitation model says into probabilities inside one company. It is always learned on other
prompts than the ones it is used on. Then it is mixed into the published predictions of the public system, only between
the models of one company: the system alone decides which company wrote the passage.
"""
import itertools, os, sys
import numpy as np
from scipy.optimize import minimize

import stack as S
import validate as V

COMPANY = {"claude": [0, 1, 2, 3, 4], "gemini": [5, 6, 7, 8], "glm": [9, 10], "gpt": [11, 12, 13, 14, 15]}
SHARES = (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)
norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)


def worth_reading(train_csv, oof_csv, share=0.01):
    """For every company: its own passages, and those the public system partly gives to it."""
    P = S.Public(oof_csv, train_csv); p, n = np.exp(norm(P.lp)), np.maximum(np.bincount(P.row, minlength=len(P.y)), 1)
    return {name: np.flatnonzero((np.bincount(P.row, p[:, F].sum(1), len(P.y)) / n > share) | np.isin(P.y, F)) for name, F in COMPANY.items()}


def token_features(lp):
    """lp: names x tokens. How much better each name explains the passage than the average name, and how steadily (the features of sanpier's public head)."""
    d, n, best = lp - lp.mean(0), lp.shape[1], lp.argmax(0); f = []
    for c in range(len(lp)): f += [d[c].mean(), d[c].std(), *np.percentile(d[c], [10, 25, 50, 75, 90]), d[c, :16].mean(), d[c, :32].mean(), d[c, :64].mean(), d[c, n // 2:].mean(), (best == c).mean()]
    for a, b in itertools.combinations(range(len(lp)), 2): e = lp[a] - lp[b]; f.append(e.mean() / (e.std() / np.sqrt(n) + 1e-6))
    return f


def head(X, t, lam):
    """Logistic regression with a ridge penalty; returns weights and constants."""
    n, d, k = len(X), X.shape[1], t.max() + 1; one = np.eye(k)[t]

    def loss(v):
        W, b = v[:d * k].reshape(d, k), v[d * k:]; z = norm(X @ W + b); g = (np.exp(z) - one) / n
        return -z[one == 1].mean() + lam * (W ** 2).sum(), np.r_[(X.T @ g + 2 * lam * W).ravel(), g.sum(0)]
    v = minimize(loss, np.zeros(d * k + k), jac=True, method="L-BFGS-B").x; return v[:d * k].reshape(d, k), v[d * k:]


class Study:
    def __init__(self, train_csv, oof_csv):
        self.P = S.Public(oof_csv, train_csv); _, _, self.y, self.prompts = V.load(train_csv); self.fold = V.folds(self.prompts)

    def judge(self, X, rows, F, lam):
        """Log-probabilities over the names F for all passages (0 for passages that were not read)."""
        full, seen = np.zeros((len(self.y), X.shape[1])), np.zeros(len(self.y), bool); full[rows], seen[rows] = X, True; own, H = seen & np.isin(self.y, F), np.zeros((len(self.y), len(F)))
        for k in range(V.N_FOLDS):
            tr, te = own & (self.fold != k), seen & (self.fold == k); mu, sd = full[tr].mean(0), full[tr].std(0) + 1e-9
            W, b = head((full[tr] - mu) / sd, np.searchsorted(F, self.y[tr]), lam); H[te] = norm((full[te] - mu) / sd @ W + b)
        return H

    def fuse(self, judges, share):
        """judges: pairs of names and log-probabilities. Instead of one table, a judge may have one for every size of a group, see stack.Public.expand()."""
        out = self.P.lp.copy()
        for F, H in judges: m = np.logaddexp.reduce(out[:, F], 1, keepdims=True); out[:, F] = m + norm(out[:, F] - m + share * self.P.expand(H))
        return out

    def line(self, name, judges):
        gains = [self.P.compare(self.fuse(judges, s), self.P.lp, 500) for s in SHARES]
        print(f"  {name:42s}" + "  ".join(f"{s}: {g['gain']:+.4f}{'*' if g['accept'] else ' '}" for s, g in zip(SHARES, gains)), flush=True)


def report(folder, train_csv, oof_csv):
    s = Study(train_csv, oof_csv); P = s.P; print(f"\npublic system {P.score(P.lp):.4f}. Gains by the weight of the judge; * = the 90% range is above zero")
    right = lambda z, F: V.bacc(P.t[np.isin(P.t, F)], np.array(F)[z[np.isin(P.t, F)][:, F].argmax(1)]); every = {}
    for name in ("claude", "gemini", "gpt"):
        found, F = {}, COMPANY[name]; f = os.path.join(folder, f"tagged_{name}.npz")
        if os.path.exists(f):
            z = np.load(f); lp = z["logp"].astype(float)[:, np.argsort(z["names"])]
            found["names in the text, 4B"] = (sorted(z["names"].tolist()), z["rows"], np.array([token_features(a[:, np.isfinite(a[0])]) for a in lp]), 0.03)
        for size in ("8B", "14B"):
            f = os.path.join(folder, f"wide_{size}.npz")
            if os.path.exists(f) and len((z := np.load(f)).get(name, [])) > 200: found[f"own change per author, {size}"] = (F, z[name + "_rows"], z[name] - z[name].mean(1, keepdims=True), 0.003)
        judges = {}
        for what, (F, rows, X, lam) in found.items():
            H, own = s.judge(X, rows, F, lam), np.isin(s.y, F); judges[what] = (F, H); every.setdefault(what, []).append((F, H))
            print(f"{name}, {what}: right in {V.bacc(s.y[own], np.array(F)[H[own].argmax(1)]):.3f} of the cases when the company is known; the public system {right(P.lp, F):.3f}"); s.line("this judge", [(F, H)])
        if found: s.line("control: constants, no model", [(F, s.judge(np.zeros((len(rows), 1)), rows, F, 1.0))])
        if len(found) > 1: s.line("all judges of this company, averaged", [(F, H / len(judges)) for F, H in judges.values()])
    for what, j in every.items():
        if len(j) == 3: s.line(what + ", all companies", j)


if __name__ == "__main__":
    report(*sys.argv[1:4])

"""What does one of our models add to a strong public system?

stupidxie's team published the out-of-fold predictions of their full system (public leaderboard 0.771) for our
training passages, on 60 test-like draws with guessed prompt groups:
https://www.kaggle.com/datasets/stupidxie/ntl-e11b-audit-oofs (CC0, file e11b_oof_rows.csv).
Mixing our own out-of-fold predictions into theirs shows whether a model is worth its time in the final notebook.

    python stack.py e11b_oof_rows.csv train.csv jobs/r01-reader-qwen3-4b/out/oof      # a reader, or any .npy files
"""
import csv, glob, os, sys
import numpy as np

import validate as V


def mixed(base, own, share, weight=0.0):
    """Log-probabilities of a strong system and of my model, mixed. share: over all authors. weight: my model's opinion on the authors of one company,
    added on top. That part never changes which company is most likely."""
    out, norm = (1 - share) * base + share * own, lambda a: a - np.logaddexp.reduce(a, 1, keepdims=True)
    for F in (np.flatnonzero(V.FAMILY == f) for f in np.unique(V.FAMILY)) if weight else ():
        m = np.logaddexp.reduce(out[:, F], 1, keepdims=True); out[:, F] = m + norm(out[:, F] - m + weight * norm(own[:, F]))
    return out


class Public:
    def __init__(self, path, train_csv):
        ids, _, self.y, self.prompts = V.load(train_csv); at = {i: n for n, i in enumerate(ids)}
        rows = list(csv.DictReader(open(path, encoding="utf-8"))); get = lambda k, f=str: np.array([f(r[k]) for r in rows])
        self.row, self.size, self.regime = get("id", at.get), get("cluster_size", int), get("regime")
        self.draw = np.unique(np.char.add(self.regime, get("draw")), return_inverse=True)[1]
        self.lp = np.array([[float(r["logp__" + m]) for m in V.LABELS] for r in rows]); self.t = self.y[self.row]
        assert (get("true_model") == np.array(V.LABELS)[self.t]).all()

    def expand(self, model):
        """model: rows x 18 log-probabilities, or {1: read alone, 2: in pairs, 4: in fours}, picked by the size of the guessed group."""
        if not isinstance(model, dict):
            return model[self.row]
        return np.where((self.size == 1)[:, None], model[1][self.row], np.where((self.size == 2)[:, None], model[2][self.row], model[4][self.row]))

    def mix(self, model, share):
        return mixed(self.lp, self.expand(model), share)

    def inside(self, model, share, base=None):
        """Add the model's opinion only between the models of one company. The public system (or base) alone decides which company wrote a passage."""
        return mixed(self.lp if base is None else base, self.expand(model), 0, share)

    def score(self, lp, only=None):
        """Mean balanced accuracy over the draws, for all draws or one regime."""
        p = lp.argmax(1); d = np.unique(self.draw[self.regime == only]) if only else np.unique(self.draw)
        return float(np.mean([V.bacc(self.t[self.draw == k], p[self.draw == k]) for k in d]))

    def compare(self, new, old, n_boot=1000):
        """Gain in recall averaged over the classes, resampling whole prompts. Every prompt appears in many draws."""
        a, b = (new.argmax(1) == self.t).astype(float), (old.argmax(1) == self.t).astype(float); P, C = np.unique(self.prompts, return_inverse=True)[1][self.row], len(V.LABELS)
        n, ga = np.zeros((P.max() + 1, C)), np.zeros((P.max() + 1, C)); np.add.at(n, (P, self.t), 1); np.add.at(ga, (P, self.t), a - b)
        rng = np.random.default_rng(V.SEED); w = rng.multinomial(len(n), np.ones(len(n)) / len(n), n_boot)
        boot = ((w @ ga) / np.maximum(w @ n, 1e-9)).mean(1); lo, hi = np.percentile(boot, [5, 95])
        return {"gain": round(float((ga.sum(0) / n.sum(0)).mean()), 4), "gain_90pct_range": [round(float(lo), 4), round(float(hi), 4)], "accept": bool(lo > 0)}

    def table(self, name, model, shares=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4)):
        print(f"{name}: public system alone {self.score(self.lp):.4f}, this model alone {self.score(self.expand(model)):.4f}")
        for what, how in (("share", self.mix), ("inside companies only, weight", self.inside)):
            for s in shares:
                m = how(model, s); print(f"  {what} {s:.2f}: {self.score(m):.4f}", self.compare(m, self.lp))

    def both(self, name, model, shares=(0, 0.1, 0.15, 0.2, 0.25), weights=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)):
        """A share over all models plus a weight inside companies. The pair is chosen on one half of the prompts and judged on the other half, so luck does not count."""
        tries = {(s, w): self.inside(model, w, self.mix(model, s)) for s in shares for w in weights}; half = np.isin(self.prompts, np.random.default_rng(1).permutation(sorted(set(self.prompts)))[::2])[self.row]
        right = lambda lp, r: V.bacc(self.t[r], lp[r].argmax(1)); fair, picked = [], []
        for r in (half, ~half): k = max(tries, key=lambda k: right(tries[k], r)); picked.append(k); fair.append(right(tries[k], ~r) - right(self.lp, ~r))
        k = max(tries, key=lambda k: self.score(tries[k])); print(f"{name}: best with share {k[0]} and weight {k[1]} inside companies, {self.score(tries[k]):.4f}", self.compare(tries[k], self.lp), f"chosen on the other half of the prompts: {np.mean(fair):+.4f} {picked}", flush=True)


if __name__ == "__main__":
    P, runs = Public(sys.argv[1], sys.argv[2]), {}
    for f in sorted(f for a in sys.argv[3:] for f in (glob.glob(os.path.join(a, "*.npy")) if os.path.isdir(a) else [a])):
        name, _, view = os.path.basename(f)[:-4].rpartition("_"); z = np.load(f).astype(float); z = z - np.logaddexp.reduce(z, 1, keepdims=True)
        if view in ("k1", "k2", "k4"): runs.setdefault(name, {})[int(view[1])] = z
        else: runs[os.path.basename(f)[:-4]] = z
    for name, z in runs.items():
        P.table(name, z); P.both(name, z)
    if len(r := {n: z for n, z in runs.items() if isinstance(z, dict)}) > 1:
        P.both("average of " + ", ".join(r), {k: np.mean([z[k] for z in r.values()], 0) for k in (1, 2, 4)})

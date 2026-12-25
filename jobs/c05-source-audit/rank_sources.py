"""Rank the pool's sources by how well they teach the difference between sibling models.

Reads pairs.csv from the audit notebook. teaches_host_auc is the score of a judge that was trained on one source only
and then had to separate the competition's own passages. Bigger sources teach more, so the size is taken out first.

    python jobs/c05-source-audit/rank_sources.py pairs.csv source_scores.csv
"""
import sys
import numpy as np
import pandas as pd


def rank(d, shrink=1.0):
    """score = pair + slope * log2(rows) + source, in log-odds. Sources seen in few pairs are pulled towards zero."""
    P, S = pd.get_dummies(d["pair"]), pd.get_dummies(d["source"])
    size, auc = np.log2(d[["n_a", "n_b"]].min(axis=1) / 500), d["teaches_host_auc"].clip(0.02, 0.98)
    X, y = np.column_stack([P, size, S]).astype(float), np.log(auc / (1 - auc)).to_numpy()
    penalty = np.r_[np.zeros(P.shape[1]), 1e-6, np.full(S.shape[1], shrink)]
    w = np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ y); g = d.groupby("source")
    out = pd.DataFrame({"effect": pd.Series(w[P.shape[1] + 1:], S.columns), "pairs": g.size(), "rows": g[["n_a", "n_b"]].min().min(axis=1), "mean_auc": g["teaches_host_auc"].mean()})
    return w[P.shape[1]], out.sort_values("effect", ascending=False)


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1]).dropna(subset=["teaches_host_auc"]); a, b = d["pair"].str.split(" / ", expand=True).T.to_numpy()
    d["family"] = [x.split("-")[0] if x.split("-")[0] == y.split("-")[0] else "mixed" for x, y in zip(a, b)]; tables = []
    for family, g in d.groupby("family"):
        slope, t = rank(g); print(f"\n{family}: {len(g)} tests, twice the rows is worth {slope:+.2f} in log-odds\n{t.round(3).to_string()}")
        tables.append(t.assign(family=family))
    pd.concat(tables).rename_axis("source").reset_index()[["family", "source", "effect", "pairs", "rows", "mean_auc"]].round(3).to_csv(sys.argv[2], index=False)

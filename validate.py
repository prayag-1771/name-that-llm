"""Validation shared by every experiment in this competition.

Folds are split by prompt, because the test prompts are new. The hidden test seems to hold only one or
two passages per prompt, so scores are also measured on random draws of that shape.
"""
import csv, json, os
import numpy as np

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
          "gpt-6-astra", "kimi-k3", "qwen3.8-max"]
FAMILY = np.array([["claude", "gemini", "glm", "gpt", "kimi", "qwen"].index(m.split("-")[0].rstrip("0123456789.")) for m in LABELS])
N_FOLDS, SEED, N_DRAWS = 5, 2026, 300


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    y = np.array([LABELS.index(r["model"]) for r in rows])
    prompts = np.array([r["prompt_id"] for r in rows])
    return [r["id"] for r in rows], [r["text"] for r in rows], y, prompts


def folds(prompts):
    """Fold number of every row. All answers to one prompt share a fold."""
    names = np.array(sorted(set(prompts)))
    order = np.random.default_rng(SEED).permutation(len(names))
    fold_of = {names[j]: k % N_FOLDS for k, j in enumerate(order)}
    return np.array([fold_of[p] for p in prompts])


def draws(prompts, n=N_DRAWS):
    """Yield test-like samples: one or two random passages from every prompt. Always the same draws."""
    rng = np.random.default_rng(SEED + 1)
    groups = [np.flatnonzero(prompts == p) for p in sorted(set(prompts))]
    for _ in range(n):
        yield np.concatenate([rng.choice(g, size=rng.integers(1, 3), replace=False) for g in groups])


def bacc(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def report(y, proba, prompts, fold=None):
    """proba: out-of-fold scores, rows x 18, in LABELS order."""
    pred = proba.argmax(1)
    d = np.array([bacc(y[i], pred[i]) for i in draws(prompts)])
    out = {"bacc": bacc(y, pred), "draw_mean": float(d.mean()), "draw_sd": float(d.std()),
           "family_acc": float(np.mean(FAMILY[pred] == FAMILY[y])),
           "bacc_if_family_known": bacc(y, np.where(FAMILY[None] == FAMILY[y][:, None], proba, -np.inf).argmax(1))}
    if fold is not None:
        out["fold_bacc"] = [round(bacc(y[fold == k], pred[fold == k]), 4) for k in range(N_FOLDS)]
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def compare(y, new, old, prompts, n_boot=2000):
    """Is `new` better than `old`? Paired test-like draws, plus a bootstrap over whole prompts."""
    a, b = new.argmax(1), old.argmax(1)
    gain = np.array([bacc(y[i], a[i]) - bacc(y[i], b[i]) for i in draws(prompts)])
    rng = np.random.default_rng(SEED + 2)
    groups = [np.flatnonzero(prompts == p) for p in sorted(set(prompts))]
    boot = []
    for _ in range(n_boot):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot.append(bacc(y[i], a[i]) - bacc(y[i], b[i]))
    lo, hi = np.percentile(boot, [5, 95])
    return {"gain": round(bacc(y, a) - bacc(y, b), 4), "draw_wins": f"{int((gain > 0).sum())}/{N_DRAWS}",
            "gain_90pct_range": [round(float(lo), 4), round(float(hi), 4)], "accept": bool(lo > 0)}


def save_oof(folder, name, proba, result):
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"{name}.npy"), proba.astype(np.float32))
    json.dump(result, open(os.path.join(folder, f"{name}.json"), "w"), indent=1)

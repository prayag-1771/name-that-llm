"""Is there a better way to put the models together than two fixed weights?

My submission mixes a public system, my reader and my imitator with weights that were chosen by hand from a few round numbers. Here four other ways
try to beat that mix. Each one learns on some prompts and is judged on others, so that luck does not count:

1. a free search over eleven models and nineteen pairs of weights for each;
2. learned weights, one per model, or one for the company and one inside it;
3. a final judge made of decision trees, which sees what every model thinks of the five best candidates;
4. specialists that only tell the models of one company apart.
"""
import time
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

import groups as G
import resumable
import stack
import study
import validate as V

run, t0 = resumable.Run(), time.time(); C, fam = len(V.LABELS), np.asarray(V.FAMILY); norm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True); load = lambda job, name: norm(np.load(G.find(f"{job}/**/{name}.npy")).astype(float))
S = stack.Public(G.find("e11b_oof_rows.csv"), G.find("train.csv")); y, prompts, fold = S.y, S.prompts, V.folds(S.prompts); P = np.unique(prompts, return_inverse=True)[1][S.row]; once = 1 / np.bincount(S.row)[S.row]  # every passage counts once, however often it was drawn
R1, R2, I4 = "ntl-r01-reader-qwen3-4b", "ntl-r02-reader-qwen3-8b", "ntl-g03-imitator-qwen3-4b"; g = np.load(G.find("ntl-g01-imitation-pilot/**/four pieces, in a row.npz")); by_size = lambda job, name: S.expand({k: load(job, f"{name}_k{k}") for k in (1, 2, 4)})
M = {"reader 4B before": by_size(R1, "qwen3-4b-base_stage1"), "reader 4B after": by_size(R1, "qwen3-4b-base_both"), "reader 8B before": by_size(R2, "qwen3-8b-base_stage1"), "reader 8B after": by_size(R2, "qwen3-8b-base_both"),
     "imitator 4B before": load(I4, "qwen3-4b-base-imitator_stage1")[S.row], "imitator 4B after": load(I4, "qwen3-4b-base-imitator_both")[S.row], "imitator small, in a row": S.expand({k: norm(g[n].astype(float)) for k, n in ((1, "all"), (2, "all k2"), (4, "all k4"))}),
     "ModernBERT": load("ntl-e05-modernbert-paced", "modernbert-base")[S.row], "DeBERTa": load("ntl-e04-deberta-v3-base", "deberta-v3-base")[S.row], "classic": load("ntl-b01-classic-baselines", "blend")[S.row], "style": load("ntl-b01-classic-baselines", "style_lr")[S.row]}
READ = stack.mixed(S.lp, M["reader 4B before"], .2, .2); NOW = stack.mixed(READ, M["imitator 4B before"], 0, .2); text = lambda d: "%+.4f (%+.4f to %+.4f)%s" % (d["gain"], *d["gain_90pct_range"], "*" if d["accept"] else " ")
def show(name, new): print(name.ljust(62), "%.4f" % S.score(new), "| to the system", text(S.compare(new, S.lp, 500)), "| to my mix", text(S.compare(new, NOW, 500)), "| %d s" % (time.time() - t0), flush=True)
def recall(z, on): r, t = z[on].argmax(1) == S.t[on], S.t[on]; return np.mean([r[t == c].mean() for c in range(C)])


print(f"public system {S.score(S.lp):.4f}; * = the 90% range is above zero"); show("my mix: reader 0.2 / 0.2, imitator 0 / 0.2", NOW)

# 1. free search, chosen on one half of the prompts and judged on the other
tries = [(n, s, w) for n in M for s in (0, .05, .1, .15, .2) for w in (0, .1, .2, .3) if s or w]
for seed in (1, 2):
    half, out = np.isin(P, np.random.default_rng(seed).permutation(P.max() + 1)[:(P.max() + 1) // 2]), np.empty_like(S.lp)
    for on in (half, ~half):
        b, best, path, t = S.lp, recall(S.lp, on), [], S.t[on]
        for _ in range(4):
            v = [np.mean([r[t == c].mean() for c in range(C)]) for n, s, w in tries for r in [stack.mixed(b[on], M[n][on], s, w).argmax(1) == t]]; k = int(np.argmax(v))
            if v[k] < best + .0005: break
            best = v[k]; b = stack.mixed(b, M[tries[k][0]], *tries[k][1:]); path.append(tries[k])
        out[~on] = b[~on]; print("  chosen:", path, "| gain where it was chosen %+.4f, on the other prompts %+.4f, my mix there %+.4f" % (recall(b, on) - recall(S.lp, on), recall(b, ~on) - recall(S.lp, ~on), recall(NOW, ~on) - recall(S.lp, ~on)), flush=True)
    show(f"free search, halves {seed}", out)


# 2. learned weights
def fit(X, t, w, lam, start):
    one, w, K = np.eye(C)[t], w / w.sum(), X.shape[2]

    def loss(v): z = norm(np.tensordot(X, v[:K], 1) + v[K:]); d = (np.exp(z) - one) * w[:, None]; return -(w * z[one == 1]).sum() + lam * ((v - start) ** 2).sum(), np.r_[np.einsum("ij,ijk->k", d, X), d.sum(0)] + 2 * lam * (v - start)
    return minimize(loss, start, jac=True, method="L-BFGS-B").x


clip, company = lambda z: np.maximum(z, -12), lambda z: np.stack([np.logaddexp.reduce(z[:, fam == fam[c]], 1) for c in range(C)], 1); names = [n for n in M if "8B" not in n]; parts = lambda z: (clip(company(z)), clip(z) - clip(company(z)))
for what, X, ones in (("one per model", np.stack([clip(S.lp)] + [clip(M[n]) for n in names], 2), 1), ("company and inside", np.stack([a for z in [clip(S.lp)] + [M[n] for n in names] for a in parts(z)], 2), 2)):
    start = np.zeros(X.shape[2] + C); start[:ones] = 1
    for lam in (.001, .1):
        z = np.empty_like(S.lp)
        for k in range(V.N_FOLDS): tr, te = fold[S.row] != k, fold[S.row] == k; v = fit(X[tr], S.t[tr], once[tr], lam, start); z[te] = norm(np.tensordot(X[te], v[:X.shape[2]], 1) + v[X.shape[2]:])
        show(f"learned weights, {what}, penalty {lam}", z)

# 3. trees over the five best candidates of my mix
K = 5; top = np.argsort(-NOW, 1)[:, :K]; r = np.arange(len(top))[:, None]; inside = lambda z: z - company(z); some = [S.lp, NOW] + [M[n] for n in names if n not in ("DeBERTa", "style")]; gap = NOW[r, top][:, :1] - NOW[r, top][:, 1:2]
X = np.stack([a[r, top] for z in some for a in (z, z - z.max(1, keepdims=True), inside(z))] + [np.broadcast_to(a, top.shape) for a in (np.arange(K), top, fam[top], S.size[:, None], gap)], 2); hit, D = top == S.t[:, None], X.shape[2]; kinds = np.zeros(D, bool); kinds[-4] = kinds[-3] = True
p = np.empty(top.shape)
for k in range(V.N_FOLDS):
    tr, te = fold[S.row] != k, fold[S.row] == k
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=10., categorical_features=kinds, early_stopping=False, random_state=0).fit(X[tr].reshape(-1, D), hit[tr].ravel(), sample_weight=np.repeat(once[tr], K)); p[te] = np.log(m.predict_proba(X[te].reshape(-1, D))[:, 1] + 1e-9).reshape(-1, K)
full = np.full_like(NOW, -30.); full[r, top] = p; full = norm(full); show("trees over the five best candidates", full)
for s in (.3, .5): show(f"  the trees with a share of {s} in my mix", norm((1 - s) * NOW + s * full))

# 4. specialists, one per company, taught only on its own passages
raw = [load(R1, "qwen3-4b-base_stage1_k4"), load(R1, "qwen3-4b-base_both_k4"), load(I4, "qwen3-4b-base-imitator_stage1"), load(I4, "qwen3-4b-base-imitator_both"), load("ntl-e05-modernbert-paced", "modernbert-base"), load("ntl-b01-classic-baselines", "blend"), load("ntl-b01-classic-baselines", "style_lr"), norm(g["all k4"].astype(float))]
z = np.load(G.find(f"{I4}/**/words_stage1.npz")); words, at = z["words"].astype(float), z["start"]; learner = type("s", (), {"y": y, "fold": fold})()
for kind in ("weights", "trees"):
    judges = []
    for name, F in study.COMPANY.items():
        rows = np.sort(g["rows " + name]); X = np.concatenate([norm(a[rows][:, F]) for a in raw], 1); own, H = np.isin(y[rows], F), np.zeros((len(y), len(F)))
        if kind == "weights": H = study.Study.judge(learner, X, rows, F, .03)
        else:
            X = np.concatenate([X, np.array([study.token_features(words[at[i]:at[i + 1]][:, F].T) for i in rows])], 1)
            for k in range(V.N_FOLDS): tr, te = own & (fold[rows] != k), fold[rows] == k; m = HistGradientBoostingClassifier(max_iter=60, learning_rate=.05, max_leaf_nodes=6, min_samples_leaf=20, l2_regularization=10., early_stopping=False, random_state=0).fit(X[tr], np.searchsorted(F, y[rows][tr])); H[rows[te]] = np.log(m.predict_proba(X[te]) + 1e-9)
        on = np.isin(y, F) & H.any(1); right = lambda a: V.bacc(y[on], np.array(F)[a[on].argmax(1)]); judges.append((F, H)); print(f"  {name}: a specialist made of {kind} is right on {right(H):.3f} when the company is known, my reader alone on {right(raw[1][:, F]):.3f}", flush=True)
    for what, base in (("on top of my mix", NOW), ("instead of the imitator", READ)):
        for s in (.1, .3, .5):
            out = base.copy()
            for F, H in judges: m = np.logaddexp.reduce(out[:, F], 1, keepdims=True); out[:, F] = m + norm(out[:, F] - m + s * H[S.row])
            show(f"specialists ({kind}) {what}, weight {s}", out)
run.finish()

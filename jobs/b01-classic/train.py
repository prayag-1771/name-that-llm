"""Step 3 baselines: cheap, different text models on the shared folds, then a submission file. CPU only."""
import os, re, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

import resumable
import validate as V

run = resumable.Run()
data = resumable.data("name-that-llm")
RERUN = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))  # the hidden-test run skips validation
WORKERS = int(os.environ.get("NTL_WORKERS", 4))
ids, text, y, prompts = V.load(os.path.join(data, "train.csv"))
text, fold = np.array(text, dtype=object), V.folds(prompts)

STOP = "the a an of to in and or but not is are was were be been it its this that these those as by for with from on at which who what when how than then so yet while because though although if only just even still rather more most less such through into over between without within their they we you one can may could would must might".split()


def style(texts):
    """Writing habits only: punctuation, rhythm and small words. No topic words."""
    rows = []
    for t in texts:
        w = re.findall(r"[A-Za-z’']+", t); n = max(len(w), 1); c = max(len(t), 1)
        s = [len(x.split()) for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()] or [0]
        low = [x.lower() for x in w]
        rows.append([1000 * t.count(p) / c for p in "—–-,;:.?!()\"“'’"] +
                    [np.log(n), len(s), np.mean(s), np.std(s), max(s), min(s), s[0], s[-1],
                     np.mean([len(x) for x in w] or [0]), len(set(low)) / n, sum(len(x) > 8 for x in w) / n,
                     sum(x.endswith("ly") for x in low) / n, sum(x.endswith("ing") for x in low) / n,
                     len(re.findall(r"\d", t)) / c, len(re.findall(r"\bnot\b[^.]{0,60}\bbut\b", t))] +
                    [low.count(x) / n for x in STOP])
    return np.array(rows)


word = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
char = lambda: TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150_000)
sty = lambda: make_pipeline(FunctionTransformer(style), StandardScaler())
MODELS = {
    "word_svc": lambda: make_pipeline(word(), LinearSVC(C=0.5)),
    "char_svc": lambda: make_pipeline(char(), LinearSVC(C=0.5)),
    "style_lr": lambda: make_pipeline(sty(), LogisticRegression(C=0.1, max_iter=2000)),
}


PARTS = ["word_svc", "char_svc", "style_lr"]  # the submission averages these three


def fit_predict(name, tr, te):
    s = MODELS[name]().fit(text[tr], y[tr]).decision_function(te)
    return s - np.logaddexp.reduce(s, 1, keepdims=True)  # log-probabilities


if not RERUN:
    todo = [(n, k) for n in MODELS for k in range(V.N_FOLDS)]
    t = time.time()
    res = Parallel(n_jobs=WORKERS)(delayed(fit_predict)(n, fold != k, text[fold == k]) for n, k in todo)
    logp = {n: np.zeros((len(y), len(V.LABELS))) for n in MODELS}
    for (n, k), s in zip(todo, res):
        logp[n][fold == k] = s
    logp["blend"] = np.mean([logp[n] for n in PARTS], 0)
    for n, s in logp.items():
        r = V.report(y, s, prompts, fold)
        V.save_oof(os.path.join(run.dir, "oof"), n, s, r)
        print(f"{n:14s} {r}", flush=True)
    print("blend against word_svc:", V.compare(y, logp["blend"], logp["word_svc"], prompts), f"{time.time() - t:.0f}s", flush=True)

test = pd.read_csv(os.path.join(data, "test.csv"))
everything = np.ones(len(y), bool)
te = test["text"].fillna("").to_numpy(object)
s = np.mean(Parallel(n_jobs=min(WORKERS, len(PARTS)))(delayed(fit_predict)(n, everything, te) for n in PARTS), 0)
sub = pd.DataFrame({"id": test["id"], "model": np.array(V.LABELS)[s.argmax(1)]})
assert sub["id"].is_unique and len(sub) == len(test) and sub["model"].isin(V.LABELS).all()
try:
    top = "/kaggle/working" if os.path.isdir("/kaggle/working") else run.dir  # Kaggle reads it from the top folder
    sub.to_parquet(os.path.join(top, "submission.parquet"), index=False)
except ImportError:  # the laptop has no parquet writer
    sub.to_csv(os.path.join(run.dir, "submission.csv"), index=False)
print(sub.head(), len(sub), flush=True)
run.finish()

"""Does a public dataset sound like the competition's own passages?

A simple judge learns from the competition data only, then names the author of every passage in a public file.
If its hit rate there is close to its own cross-validated hit rate, the file is written like the competition's passages.

    python hostlike.py data/name-that-llm/train.csv FILE.csv [FILE.csv ...]     (columns: text, model)
"""
import os, re, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import validate as V

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs", "c05-source-audit"))
from style import style


def log_softmax(s):
    return s - np.logaddexp.reduce(s, 1, keepdims=True)


class Judge:
    """Average of a word model, a character model and a writing-style model."""

    def __init__(self, text, y):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        self.char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000)
        self.scale = StandardScaler()
        self.a = LinearSVC(C=0.5).fit(self.word.fit_transform(text), y)
        self.b = LinearSVC(C=0.5).fit(self.char.fit_transform(text), y)
        self.c = LogisticRegression(C=0.1, max_iter=2000).fit(self.scale.fit_transform(style(text)), y)

    def __call__(self, text):
        z = np.clip(self.scale.transform(style(text)), -6, 6)
        return (log_softmax(self.a.decision_function(self.word.transform(text))) + log_softmax(self.b.decision_function(self.char.transform(text)))
                + log_softmax(self.c.decision_function(z))) / 3


def habits(text):
    share = lambda f: round(float(np.mean([bool(f(x)) for x in text])), 2)
    return {"median words": int(np.median([len(x.split()) for x in text])), "long dash": share(lambda x: "—" in x), "curly quotes": share(lambda x: re.search("[‘’“”]", x))}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _, text, y, prompts = V.load(sys.argv[1]); text, fold, L = np.array(text, object), V.folds(prompts), np.array(V.LABELS)
    own = np.zeros((len(y), len(L)))
    for k in np.unique(fold):
        own[fold == k] = Judge(text[fold != k], y[fold != k])(text[fold == k])
    hit = np.array([np.mean(own[y == c].argmax(1) == c) for c in range(len(L))]); judge = Judge(text, y)
    print(f"competition passages, by folds: {hit.mean():.3f}", habits(text))
    for f in sys.argv[2:]:
        d = pd.read_csv(f, encoding="utf-8-sig"); d = d[d["model"].isin(V.LABELS)]; t, z = d["text"].astype(str).to_numpy(object), d["model"].map(V.LABELS.index).to_numpy()
        guess, seen = judge(t).argmax(1), np.unique(z); here = {c: np.mean(guess[z == c] == c) for c in seen}
        print(f"\n{f}: {len(d)} passages, {len(seen)} models. Judge right {np.mean(list(here.values())):.3f}, on the competition's passages of these models {hit[seen].mean():.3f}", habits(t))
        for c in seen:
            print(f"  {L[c]:24s} here {here[c]:.2f}  competition {hit[c]:.2f}   long dash {habits(t[z == c])['long dash']:.2f} / {habits(text[y == c])['long dash']:.2f}")

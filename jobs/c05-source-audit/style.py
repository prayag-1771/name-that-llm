"""Writing habits as numbers: punctuation, rhythm and small words. No topic words."""
import re
import numpy as np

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

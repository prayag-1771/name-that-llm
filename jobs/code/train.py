"""Loads every shared file of the repository, runs a quick check of the scoring and grouping code, and keeps the files as output, so that other notebooks can use them."""
import ast, glob, os, shutil
import numpy as np

import grouping
import resumable
import validate as V

run = resumable.Run()
for f in sorted(glob.glob("/tmp/code/*.py")):
    s = open(f, encoding="utf-8").read(); ast.parse(s); print(f"{os.path.basename(f):16s} {len(s.splitlines()):4d} lines  {(ast.get_docstring(ast.parse(s)) or '').splitlines()[0] if ast.get_docstring(ast.parse(s)) else ''}")
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold = V.folds(prompts)
assert all(len(set(fold[prompts == p])) == 1 for p in set(prompts)); perfect = np.log(np.eye(len(V.LABELS))[y] + 1e-9)
print("a perfect answer scores", V.report(y, perfect, prompts)["bacc"], "- random answers score", V.report(y, np.random.default_rng(0).random((len(y), len(V.LABELS))), prompts)["bacc"])
i = next(V.draws(prompts, 1)); W = grouping.topic_vectors([text[j] for j in i], text)
print("guessing which of", len(i), "passages share a prompt:", grouping.quality(grouping.link(np.asarray((W @ W.T).todense()), 0.12), np.unique(prompts[i], return_inverse=True)[1]))
os.makedirs(os.path.join(run.dir, "code"), exist_ok=True)
for f in glob.glob("/tmp/code/*.py"):
    if os.path.basename(f) != "train.py": shutil.copy(f, os.path.join(run.dir, "code"))
run.finish()

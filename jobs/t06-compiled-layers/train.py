"""Do compiled layers make the real training faster, with two GPUs in one program?

The reader: two short trainings go on from the same weights, as usual and compiled. Everything else is the same, so the losses and
the held-out scores must agree too. The imitator: how much memory and time do its real training steps need, as usual and compiled?
"""
import os, re, subprocess, sys, time

import resumable

IMITATOR = '''
import os, time, numpy as np, torch, groups as G, imitator as I, resumable, validate as V
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
run, say = resumable.Run(), lambda *a: print("[imitator]", *a, flush=True); folder = snapshot_download(os.environ["NTL_MODEL"], allow_patterns=["*.json", "*.safetensors", "*.txt"]); tok = AutoTokenizer.from_pretrained(folder)
_, text, y, _ = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X = G.tokenise(tok, text, G.LONGEST); ids = np.concatenate(X); common, habit = G.habits(ids, np.r_[0, np.cumsum([len(x) for x in X])], y, np.ones(len(y)))
seen = np.union1d(ids, np.random.default_rng(0).choice(151_643, 50_000, replace=False)); e = I.Engine(run, say, folder, {"common": common, "habit": habit, "seen": seen}, G.Layout(tok).end)  # about as many words as in the public pool
t = time.time(); e.rehearse(X, y, 2e-4); say(f"the largest batches: {time.time() - t:.0f} s, peak memory {e.memory():.1f} GB, {I.CKPT} layers computed twice, {len(e.trainer.nets[0].head)} words scored")
plan = e.plan(X, np.random.default_rng(1).permutation(len(X)), 1); e.fit(X, y, plan[:3], 2e-4); t = time.time(); e.fit(X, y, plan[3:33], 2e-4); [torch.cuda.synchronize(d) for d in range(torch.cuda.device_count())]; s = time.time() - t
rows = [i for m in plan[3:33] for b in m for i in b]; say(f"30 steps: {s / 30:.2f} s per step, {len(rows) / s:.1f} passages and {sum(len(X[i]) for i in rows) / s:.0f} word pieces per second, {len(plan[3])} batches per step")
'''
run, t0 = resumable.Run(), time.time(); here = os.path.dirname(os.path.abspath(resumable.__file__)); say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)


def start(name, code, **e):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([here, os.environ.get("PYTHONPATH", "")]), "RUN_DIR": "/tmp/run-" + name.replace(" ", "-"), "RUN_JOB": name, "RUN_START": str(time.time()), "RUN_BUDGET_S": "1000000", "RUN_MIN_PROGRESS": "0", **e}
    return subprocess.Popen([sys.executable, "-u", "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")


def imitator(name, **e):
    p = start(name, IMITATOR, **e); last = []
    for l in p.stdout:
        last = [*last[-25:], l.rstrip()[:300]]
        if l.startswith("[imitator]"): print(f"{name}: {l.rstrip()[:260]}", flush=True)
    say(name, "finished" if p.wait() == 0 else "FAILED\n" + "\n".join(last))


imitator("imitator as usual")
for name, on in (("reader as usual", "0"), ("reader compiled", "1")):
    t, marks = time.time(), []; p = start(name, "import reader; reader.main()", NTL_COMPILE=on)
    for l in p.stdout:
        if re.search(r"^\[ *\d+s\]|Error|error:|finite", l): print(f"{name}: {l.rstrip()[:260]}", flush=True)
        if m := re.match(r"\[ *(\d+)s\] (?:held-out score at step|step) (\d+)", l): marks.append(tuple(map(int, m.groups())))
        if len(marks) == 2: p.kill()  # everything is known
    say(name, f"ended after {time.time() - t:.0f} s;", f"{(marks[1][0] - marks[0][0]) / (marks[1][1] - marks[0][1]):.2f} s per step between steps {marks[0][1]} and {marks[1][1]}" if len(marks) == 2 else "NOT ENOUGH STEPS")
imitator("imitator compiled", NTL_COMPILE="1"); run.finish()

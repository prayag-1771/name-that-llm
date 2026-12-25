"""Do compiled layers make the real training faster, with two GPUs in one program? Two short trainings go on from the same reader: as usual and compiled.

Everything else is the same, so the losses and the held-out scores must agree too.
"""
import os, re, subprocess, sys, time

import resumable

run, t0 = resumable.Run(), time.time(); here = os.path.dirname(os.path.abspath(resumable.__file__)); say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)
for name, on in (("as usual", 0), ("compiled", 1)):
    d, t, marks = f"/tmp/run-{on}", time.time(), []; env = dict(os.environ, NTL_COMPILE=str(on), PYTHONPATH=os.pathsep.join([here, os.environ.get("PYTHONPATH", "")]), RUN_DIR=d, RUN_JOB=name, RUN_START=str(t), RUN_BUDGET_S="1000000", RUN_MIN_PROGRESS="0")
    p = subprocess.Popen([sys.executable, "-u", "-c", "import reader; reader.main()"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for l in p.stdout:
        if re.search(r"^\[ *\d+s\]|Error|error:|finite", l): print(f"{name}: {l.rstrip()[:260]}", flush=True)
        if m := re.match(r"\[ *(\d+)s\] (?:held-out score at step|step) (\d+)", l): marks.append(tuple(map(int, m.groups())))
        if len(marks) == 2: p.kill()  # everything is known
    say(name, f"ended after {time.time() - t:.0f} s;", f"{(marks[1][0] - marks[0][0]) / (marks[1][1] - marks[0][1]):.2f} s per step between steps {marks[0][1]} and {marks[1][1]}" if len(marks) == 2 else "NOT ENOUGH STEPS")
run.finish()

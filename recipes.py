"""Which recipe trains the better reader? Short, equally long trainings of one small model, each with one change.

Every recipe learns from the public pool only and is scored on all competition passages, read alone, in pairs and in fours.
Accuracy is a coarse measure for short runs, so recipes are compared by the log-probability of the right author,
passage by passage. Scores are first adjusted per model on other prompts, as the later training on competition data would do.
Each GPU trains one recipe at a time. Finished recipes are kept, so the job can continue in a later session.
"""
import json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
from huggingface_hub import snapshot_download
from scipy.optimize import minimize

import groups as G
import resumable
import validate as V

RECIPES = json.loads(os.environ["NTL_RECIPES"])  # name -> settings; the first one is the reference, all others change one thing
run, t0, HOURS, lock = resumable.Run(), time.time(), [], Lock(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); fold = V.folds(prompts)


def train(name, gpu):
    if time.time() + 3600 * max(HOURS, default=0.0) * 1.05 > run.deadline: return  # it would not finish in this session
    d, t = os.path.join(tempfile.gettempdir(), name.replace(" ", "-")), time.time(); shutil.rmtree(d, ignore_errors=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.abspath(resumable.__file__)), os.environ.get("PYTHONPATH", "")]), RUN_DIR=d, RUN_JOB=name, RUN_START=str(t), RUN_BUDGET_S="1000000", RUN_MIN_PROGRESS="0", NTL_ONLY1="1", NTL_DEVICES=f"cuda:{gpu}",
               **{k: str(v) for k, v in RECIPES[name].items()}); env.pop("RUN_SYNC_DATASET", None)
    r = subprocess.run([sys.executable, "-u", "-c", "import reader; reader.main()"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:  # not tried again, so that one bad recipe cannot use up the GPU hours
        with lock: run.mark_done(name + " failed")
        say(name, "FAILED", r.stdout[-1500:], r.stderr[-2500:]); return
    f = next(f for f in os.listdir(f"{d}/oof") if f.endswith("_stage1_k1.npy"))[:-6]; out = {k: np.load(f"{d}/oof/{f}{k}.npy") for k in ("k1", "k2", "k4")}
    np.savez_compressed(os.path.join(run.dir, f"{name}.npz"), **out); HOURS.append((time.time() - t) / 3600)
    with lock: run.mark_done(name)
    print("\n".join(l for l in r.stdout.splitlines() if "groups," in l or "peak memory" in l or "held-out" in l or "stage1 mix" in l)); say(name, f"done in {HOURS[-1]:.2f} h"); shutil.rmtree(d, ignore_errors=True)


def adjusted(s):
    """Scores with one constant per model and one temperature, learned on the other folds."""
    out = np.zeros_like(s, dtype=float)
    for k in range(V.N_FOLDS):
        i, t = fold != k, np.eye(18)[y]

        def loss(b):
            z = s[i] * b[18] + b[:18]; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True); g = (p - t[i]) / i.sum()
            return -np.log(p[t[i] == 1] + 1e-12).mean() + 1e-3 * (b[:18] ** 2).sum(), np.r_[g.sum(0) + 2e-3 * b[:18], (g * s[i]).sum()]
        b = minimize(loss, np.r_[np.zeros(18), 1.0], jac=True, method="L-BFGS-B").x; z = s[~i] * b[18] + b[:18]; out[~i] = z - np.logaddexp.reduce(z, 1, keepdims=True)
    return out


def report():
    done = [n for n in RECIPES if run.is_done(n)]
    if not done or done[0] != next(iter(RECIPES)): return
    S = {n: dict(np.load(os.path.join(run.dir, f"{n}.npz"))) for n in done}
    for n in S: S[n] = {**S[n], "mix": np.mean([S[n][k] for k in ("k1", "k2", "k4")], 0)}
    A = {n: {k: adjusted(v) for k, v in S[n].items()} for n in S}; right = lambda s: s[np.arange(len(y)), y]
    same = V.FAMILY[None] == V.FAMILY[y][:, None]; names = np.unique(prompts); at = np.searchsorted(names, prompts); rng = np.random.default_rng(V.SEED); draws = rng.integers(0, len(names), (2000, len(names)))
    print(f"\n{'recipe':22s} accuracy alone/pairs/fours/mix      company right   gain in log-probability (mix), 90% range        inside the company, 90% range")
    for n in S:
        gain, cells = {}, []
        for what, f in (("all", right), ("inside", lambda s: right(s - np.logaddexp.reduce(np.where(same, s, -np.inf), 1, keepdims=True)))):
            d = f(A[n]["mix"]) - f(A[done[0]]["mix"]); per = np.bincount(at, d) / np.bincount(at); b = per[draws].mean(1); cells.append(f"{d.mean():+.4f} ({np.percentile(b, 5):+.4f} to {np.percentile(b, 95):+.4f})")
        print(f"{n:22s} " + " / ".join(f"{V.bacc(y, A[n][k].argmax(1)):.3f}" for k in ("k1", "k2", "k4", "mix")) + f"   {np.mean(V.FAMILY[A[n]['mix'].argmax(1)] == V.FAMILY[y]):.3f}   {cells[0]}   {cells[1]}", flush=True)


over = lambda n: run.is_done(n) or run.is_done(n + " failed"); gpus = int(os.environ.get("NTL_GPUS", 0)) or subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
for n in filter(None, os.environ.get("NTL_KNOWN", "").split(",")):  # results of an earlier job with the same settings and the same code
    if not run.is_done(n): shutil.copyfile(G.find(n + ".npz"), os.path.join(run.dir, n + ".npz")); run.mark_done(n)
todo = [n for n in RECIPES if not over(n)]; say(len(todo), "recipes to train on", gpus, "GPUs")
if not os.path.isdir(os.environ["NTL_MODEL"]):  # once, before two trainings ask for it at the same time
    snapshot_download(os.environ["NTL_MODEL"], allow_patterns=["*.json", "*.safetensors", "*.txt"], ignore_patterns=["consolidated*"])


def work(g):
    while todo and not run.out_of_time(): train(todo.pop(0), g)


list(ThreadPoolExecutor(gpus).map(work, range(gpus))); report()
assert not run.is_done(next(iter(RECIPES)) + " failed"), "the reference recipe failed, so there is nothing to compare with"
if all(over(n) for n in RECIPES): run.finish()
else: print("[run] PAUSED: some recipes are left for the next session", flush=True)

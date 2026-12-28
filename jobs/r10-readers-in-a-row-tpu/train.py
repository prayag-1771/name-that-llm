"""Several readers in one TPU session, one after the other, because the line for a TPU is long. Each runs as its own program, so that the chips are free again for the next one."""
import importlib.util, json, os, shutil, subprocess, sys, time

missing = [p for p in ("optax", "transformers", "safetensors", "huggingface_hub", "pyarrow", "torch") if importlib.util.find_spec(p) is None]
if missing: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
import resumable

run = resumable.Run(); say = lambda *a: print(f"[session {(time.time() - resumable.START) / 3600:.2f} h]", *a, flush=True)
for r in json.loads(os.environ["READERS"]):
    name, left = r["name"], (run.deadline - time.time()) / 3600
    if run.is_done(name): continue
    folder = os.path.join(run.dir, name); begun = resumable.read_state(folder)
    if left < (0.5 if begun else r["least_h"]): say(f"{left:.2f} h left, too short for {name}"); break
    say("next:", name); env = {**os.environ, "RUN_DIR": folder, "RUN_JOB": f"{os.environ['RUN_JOB']}-{name}", "RUN_MIN_PROGRESS": "0", **{"NTL_" + k: str(v) for k, v in r["env"].items()}}
    code = subprocess.run([sys.executable, "-u", "-c", "import reader_jax; reader_jax.main()"], env=env, cwd=os.path.dirname(os.path.abspath(resumable.__file__))).returncode; state = resumable.read_state(folder) or {}
    if resumable.WHERE == "kaggle":  # room for the next model: only the one that reader_jax.fetch() has just downloaded, and only on Kaggle's own machine
        for home in (os.path.expanduser("~"), "/tmp", "/dev/shm"): shutil.rmtree(os.path.join(home, "models", "models--" + r["env"]["MODEL"].replace("/", "--")), ignore_errors=True)
    say(name, "ended with code", code, "| finished:", state.get("finished"))
    if state.get("finished") or code: run.mark_done(name)  # one that failed is not tried again by itself
    else: break  # the time is used up, the next session goes on here
say("done:", run.state["done"]); run.finish() if len(run.state["done"]) == len(json.loads(os.environ["READERS"])) else run.sync(wait=True)

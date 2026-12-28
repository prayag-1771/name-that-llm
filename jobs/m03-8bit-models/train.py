"""The frozen parts of my TPU readers in 8 bits, stored as Kaggle models: a scored run is offline, and Kaggle's machines read models much faster than the output of other notebooks."""
import os, shutil, time

import kagglehub
import qwen3_jax as Q
import reader_jax as J
import resumable

MODELS = {"muse8": ("meta-models/Muse-Glimmer-1.5-30B", 40, "Apache 2.0"), "phi4-8": ("microsoft/phi-4", 40, "MIT")}
run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
for name in os.environ["NAMES"].split():
    model, layers, licence = MODELS[name]; out = f"/tmp/out/{name}"; folder = J.fetch(model, layers); say(model, "downloaded"); Q.pack(folder, out, layers)
    files = {f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))}; say(len(files), "files,", round(sum(files.values()) / 1e9, 1), "GB", {f: round(s / 1e9, 2) for f, s in files.items()}); assert len(files) <= 50
    kagglehub.model_upload(f"{os.environ['STORE']}/{name}", out, license_name=licence, version_notes=f"first {layers} layers of {model}, 8 bits, one scale per output column"); say(name, "stored"); shutil.rmtree(out); shutil.rmtree(folder.split("/snapshots/")[0]); run.mark_done(name)
run.finish()

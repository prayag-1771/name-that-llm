"""Everything of my own that a submission needs, as one Kaggle model with numbered versions: my code and the trained parts of my readers. A notebook names the version it uses, so a newer one never changes a run that is still being scored."""
import glob, hashlib, json, os, shutil, time

import kagglehub
import resumable

run, t0, out = resumable.Run(), time.time(), "/tmp/own"; say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); os.makedirs(out + "/code")
for f in sorted(glob.glob("/tmp/code/*.py")):
    if os.path.basename(f) != "train.py": shutil.copy(f, out + "/code")
for name, (source, files) in json.loads(os.environ["PARTS"]).items():
    os.makedirs(f"{out}/{name}")
    for f in files:
        hits = sorted(glob.glob(f"/kaggle/input/**/{source}/**/{f}", recursive=True)); assert len(hits) == 1, (source, f, hits); shutil.copy(hits[0], f"{out}/{name}/")
found = sorted(f for f in glob.glob(out + "/**/*", recursive=True) if os.path.isfile(f)); assert len(found) <= 50
for f in found: say(os.path.relpath(f, out), round(os.path.getsize(f) / 1e6, 2), "MB", hashlib.sha256(open(f, "rb").read()).hexdigest()[:12])
kagglehub.model_upload(os.environ["STORE"], out, license_name="Apache 2.0", version_notes=os.environ["NOTES"]); say("stored"); run.finish()

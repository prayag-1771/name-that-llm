"""The first 40 layers of Muse Glimmer 30B in 8 bits, so that two T4 can read with it offline. The whole is bigger than the output of one notebook, so two notebooks write one part each."""
import os

import qwen3_jax as Q
import reader_jax as J
import resumable

A = ("gate", "up"); B = ("n1", "n2", "p1", "p2", "q", "k", "v", "o", "down", "ag"); part = {"A": A, "B": B}[os.environ["PART"]]
run = resumable.Run(); folder = J.fetch(J.MODEL, J.KEEP); print("downloaded", flush=True); out = os.path.join(run.dir, "muse"); Q.pack(folder, out, J.KEEP, only=part)
if os.environ["PART"] == "A": [os.remove(os.path.join(out, f)) for f in os.listdir(out) if f.split(".")[0] not in ("gate", "up", "gate_size", "up_size")]  # the small files come with part B
for f in sorted(os.listdir(out)): print(f, round(os.path.getsize(os.path.join(out, f)) / 1e9, 2), "GB")
run.finish()

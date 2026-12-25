"""The whole TPU training on a free CPU that pretends to be eight chips: a tiny model, little data and one interruption."""
import os, re, subprocess, sys, time
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

import resumable

run, folder = resumable.Run(), "/tmp/tiny-reader"; AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base").save_pretrained(folder); torch.manual_seed(0)
AutoModel.from_config(AutoConfig.for_model("qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=9, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=151936,
                                           max_position_embeddings=4096, initializer_range=0.1)).save_pretrained(folder)


def go(name, split, budget):
    """One session of the trainer, stopped after `budget` seconds. Returns what it printed and how long it took."""
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.abspath(resumable.__file__)), RUN_DIR=f"/tmp/{name}", RUN_JOB=name, RUN_START=str(time.time()), RUN_BUDGET_S=str(budget), RUN_MIN_PROGRESS="0", NTL_MODEL=folder, NTL_KEEP="8", NTL_SMOKE="1200",
               NTL_TOKENS="1024", NTL_INT8="1", NTL_SPLIT=str(split), XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu")
    env.pop("RUN_SYNC_DATASET", None); t = time.time(); r = subprocess.run([sys.executable, "-u", "-c", "import reader_jax; reader_jax.main()"], env=env, capture_output=True, text=True); t = time.time() - t
    print(f"\n===== {name}, {split} chip(s) per copy of the model: {t:.0f} s, exit code {r.returncode}\n" + r.stdout[-5000:], flush=True); assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout, t


text, took = go("whole", 1, 10 ** 6); assert "FINISHED" in text
at = lambda what: float(re.search(r"\[ *(\d+)s\] [^\n]*" + what, text)[1]); last = float(re.findall(r"\[ *(\d+)s\]", text)[-1])
half = took - last + (at("at step 4: ") + at("at step 8: ")) / 2  # start-up time, then somewhere between two looks at the held-out score
text, _ = go("cut", 1, half); assert "PAUSED" in text and "stage1 k1" not in text, "the break did not fall into stage 1"
text, _ = go("cut", 1, 10 ** 6); assert "resumed at step" in text and "FINISHED" in text
for f in ("stage1.npz", "final.npz"):
    a, b = np.load(f"/tmp/whole/{f}"), np.load(f"/tmp/cut/{f}"); gap = max(float(np.abs(a[k] - b[k]).max() / (np.abs(a[k]).max() + 1e-9)) for k in a.files); print(f, "with and without the break: largest relative difference", gap)
    assert gap < 0.02, "a break changes the result"
text, _ = go("shared", 2, 10 ** 6); assert "FINISHED" in text
print("REHEARSAL PASSED"); run.finish()

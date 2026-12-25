"""The whole TPU training on a free CPU that pretends to be eight chips: a tiny model, little data and one interruption."""
import os, re, subprocess, sys, time
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import resumable


def rehearse(trainer, layers, **settings):
    """trainer: reader_jax or imitator_jax. The scores mean nothing here, the model is random."""
    folder = f"/tmp/tiny-{trainer}"; AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base").save_pretrained(folder); torch.manual_seed(0)
    AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=151936,
                                                          max_position_embeddings=4096, initializer_range=0.1, tie_word_embeddings=False)).save_pretrained(folder)

    def go(name, split, budget):
        """One session of the trainer, stopped after `budget` seconds. Returns what it printed."""
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.abspath(resumable.__file__)), RUN_DIR=f"/tmp/{trainer}-{name}", RUN_JOB=name, RUN_START=str(time.time()), RUN_BUDGET_S=str(budget), RUN_MIN_PROGRESS="0", NTL_MODEL=folder, NTL_SMOKE="1200",
                   NTL_TOKENS="1024", NTL_INT8="1", NTL_SPLIT=str(split), XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu", **settings)
        env.pop("RUN_SYNC_DATASET", None); t = time.time(); r = subprocess.run([sys.executable, "-u", "-c", f"import os, time, {trainer}; print('started after', time.time() - float(os.environ['RUN_START'])); {trainer}.main()"], env=env, capture_output=True, text=True); t = time.time() - t
        print(f"\n===== {trainer} {name}, {split} chip(s) per copy of the model: {t:.0f} s, exit code {r.returncode}\n" + r.stdout[-5000:], flush=True); assert r.returncode == 0, r.stderr[-3000:]
        return r.stdout
    text = go("whole", 1, 10 ** 6); assert "FINISHED" in text
    looks = [float(t) for t in re.findall(r"\[ *(\d+)s\] held-out score at step", text)]
    half = float(re.search(r"started after ([\d.]+)", text)[1]) + (looks[1] + looks[2]) / 2  # start-up time, then somewhere between two looks at the held-out score
    text = go("cut", 1, half); assert "PAUSED" in text and "] stage1" not in text, "the break did not fall into stage 1"
    text = go("cut", 1, 10 ** 6); assert "resumed at step" in text and "FINISHED" in text
    for f in ("stage1.npz", "final.npz"):
        a, b = np.load(f"/tmp/{trainer}-whole/{f}"), np.load(f"/tmp/{trainer}-cut/{f}"); gap = max(float(np.abs(a[k] - b[k]).max() / (np.abs(a[k]).max() + 1e-9)) for k in a.files); print(f, "with and without the break: largest relative difference", gap)
        assert gap < 0.02, "a break changes the result"
    text = go("shared", 2, 10 ** 6); assert "FINISHED" in text; print("REHEARSAL PASSED", flush=True)

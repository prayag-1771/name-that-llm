"""How fast can a 4B imitator train on two T4 GPUs? Real training steps with one change after another, all in one program.

A step holds the same number of word pieces every time. Small batches fit into the memory as they are. Large ones need some layers
computed twice, and the trainer finds out by itself how many. Compiled layers do not go together with that, see gpu.py.
"""
import gc, os, time
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import groups as G
import imitator as I
import resumable
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True); cards = range(torch.cuda.device_count())
load = lambda name: snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"]); BIG, SMALL = os.environ["NTL_MODEL"], os.environ["NTL_SMALL"]
tok = AutoTokenizer.from_pretrained(load(BIG)); _, text, y, _ = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X = G.tokenise(tok, text, G.LONGEST); ids = np.concatenate(X)
common, habit = G.habits(ids, np.r_[0, np.cumsum([len(x) for x in X])], y, np.ones(len(y))); words = {"common": common, "habit": habit, "seen": np.union1d(ids, np.random.default_rng(0).choice(151_643, 50_000, replace=False))}  # about as many words as in the public pool


def clock(e, name, steps=30):
    for d in cards: torch.cuda.reset_peak_memory_stats(d)
    e.rehearse(X, y, 2e-4); plan = e.plan(X, np.random.default_rng(1).permutation(len(X)), 1); e.fit(X, y, plan[:3], 2e-4); t = time.time(); e.fit(X, y, plan[3:3 + steps], 2e-4); s = time.time() - t; rows = [i for m in plan[3:3 + steps] for b in m for i in b]
    say(f"{name}: {len(rows) / s:.1f} passages and {sum(len(X[i]) for i in rows) / s:.0f} word pieces per second, {s / steps:.2f} s per step of {len(plan[3])} batches, peak memory {e.memory():.1f} GB, {I.CKPT} layers computed twice")


e = I.Engine(run, say, load(BIG), words, G.Layout(tok).end); say("4B model ready")
if os.environ.get("NTL_PART") != "large":  # the first run timed these, and then showed that the trainer could not recover from a full memory
    I.TOKENS = 512; clock(e, "batches of 512")
    I.CHUNK = 128; clock(e, "batches of 512, 128 words at a time"); I.CHUNK = 256
    t = time.time(); e.compile(); say(f"compiling took {time.time() - t:.0f} s"); clock(e, "batches of 512, compiled"); e.plain()
I.TOKENS = 1024; clock(e, "batches of 1,024")
del e; gc.collect(); torch.cuda.empty_cache(); I.CKPT, I.TOKENS, I.CHUNK = 0, 2048, 256
if os.path.exists(note := os.path.join(run.dir, "twice.txt")): os.remove(note)
e = I.Engine(run, say, load(SMALL), words, G.Layout(tok).end); clock(e, "1.7B model, batches of 2,048", 10); run.finish()

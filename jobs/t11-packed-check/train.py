"""Does the 8-bit GPU version of a reader give the scores that its TPU version gave? And would any number on the way be too large for the 16-bit numbers of a GPU? On a free CPU, with the real model and real passages."""
import glob, os, time
import numpy as np
import torch
from torch.overrides import TorchFunctionMode

import groups as G
import packed as K
import resumable
import validate as V

t0, run = time.time(), resumable.Run(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); find = lambda p: sorted(glob.glob("/kaggle/input/**/" + p, recursive=True))[0]
folder, tag, many = os.path.dirname(find(os.environ["BASE"] + "/**/gate_size.npy")), os.environ["TAG"], int(os.environ["GROUPS"])
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); tok = G.tokenizer(folder); lay, X = G.Layout(tok), G.tokenise(tok, text); say(folder, "| end", lay.end, "| tags", [tok.decode(t) for t in lay.tags])
plan = sorted((g for g in G.split_all(np.arange(len(y)), y, prompts, 5, 2) if len(g) == 2), key=lay.length(X)); plan = plan[len(plan) // 20::len(plan) // many][:many]; rows = np.concatenate(plan); say(len(plan), "groups, words", [int(lay.length(X)(g)) for g in plan])


class Largest(TorchFunctionMode):
    """Remembers the largest number that any step of the calculation produced."""
    top, on = {}, True

    def __torch_function__(self, f, types, args=(), kwargs=None):
        r = f(*args, **(kwargs or {}))
        if self.on and isinstance(r, torch.Tensor) and r.is_floating_point() and r.numel() > 1: n = getattr(f, "__name__", str(f)); self.top[n] = max(self.top.get(n, 0.0), float(r.detach().abs().max()))
        return r


def norm(*a, f=K.rms):  # calculates with 32 bits inside, only its result counts
    Largest.on = False; r = f(*a); Largest.on = True; return r * 1.0


K.rms = norm; net = K.Packed(folder, find(f"{os.environ['READER']}/**/stage1.npz"), ["cpu"], dtype=torch.float32); say("model loaded"); layer = net.layer


def watched(*a):  # only the layers calculate with 16 bits on a GPU
    with Largest(): return layer(*a)


net.layer = watched
for name in ("stage1", "final"):
    if name == "final": net.learned(find(f"{os.environ['READER']}/**/final.npz"))
    out = np.full((len(y), len(V.LABELS)), np.nan, np.float32); Largest.top = {}
    for b in plan:
        *a, r = lay.arrays(X, [b])
        out[r] = net(*[torch.from_numpy(z) for z in a]).log_softmax(-1).numpy(); say(name, "group", b.tolist(), "right", (out[r].argmax(1) == y[r]).tolist())
    say(name, "largest numbers:", {k: round(v, 1) for k, v in sorted(Largest.top.items(), key=lambda x: -x[1])[:8]})
    if name == "stage1":
        tpu = np.load(find(f"{os.environ['READER']}/**/{tag}_stage1_k2.npy")).astype(np.float32); tpu -= np.logaddexp.reduce(tpu, 1, keepdims=True); gap = np.abs(np.exp(out[rows]) - np.exp(tpu[rows]))
        say("probabilities against the TPU version: largest gap", round(float(gap.max()), 4), "average gap", round(float(gap.mean()), 5), "| same answer", float((out[rows].argmax(1) == tpu[rows].argmax(1)).mean()), "| right", float((out[rows].argmax(1) == y[rows]).mean()))
        assert gap.max() < 0.12 and gap.mean() < 0.004, "the versions differ"
    assert max(Largest.top.values()) < 60000, "too large for 16 bits"
print("MATCH"); run.finish()

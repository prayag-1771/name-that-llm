"""Runs a trained reader or imitator on unseen passages, offline.

As a command, for use inside a larger notebook:
    python predict.py --query q.csv --groups g.npy --base FOLDER --weights stage1.pt final.pt --out scores.npz    a reader, averaged over both
    python predict.py --query q.csv --words words.npz --base FOLDER --weights final.npz --out scores.npz    an imitator
q.csv has the columns id and text; g.npy holds one group number per row. Weights may come from a GPU (.pt) or a TPU (.npz). Several weights of one
reader share the loaded model, so a second opinion costs only the reading.
FOLDER is the original model, or its 8-bit form from qwen3_jax.pack(), which needs less memory and can be shared by several GPUs.
"""
import argparse, gc, glob, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import groups as G
import grouping as R
import packed as K
import reader as T
import validate as V


def base(name):
    """Folder of the original model among the notebook's inputs, e.g. base("4b-base")."""
    hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if name in p]
    assert hits, f"model {name} is not attached"
    return sorted(hits)[0]


JAX = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def load_weights(path):
    """Trained weights by the names reader.py uses. A .npz file comes from reader_jax.py, where layers are stacked and matrices lie on their side."""
    if not str(path).endswith(".npz"):
        return torch.load(path, map_location="cpu")
    z = np.load(path); num = lambda a: torch.from_numpy(np.array(a, np.float32)); out = {}
    for k, name in JAX.items():
        for w in "ab":
            for n, m in enumerate(z[f"['lora']['{k}']['{w}']"]): out[f"lm.layers.{n}.{name}.{w}"] = num(m.T)
    for n, (g, b) in enumerate(zip(z["['gain']"], z["['bias']"])): out[f"norms.{n}.weight"], out[f"norms.{n}.bias"] = num(g), num(b)
    return {**out, "alone.weight": num(z["['alone']"].T), "alone.bias": num(z["['out']"]), "versus.weight": num(z["['versus']"].T)}


def pieces(group, most=4):
    """A reader sees at most four answers at once, so larger groups are cut into even parts."""
    rows = np.arange(len(group)); return [part for g in np.unique(group) for part in np.array_split(rows[group == g], -(-int((group == g).sum()) // most))]


def learned(nets, weights):
    """Gives the readers their trained weights."""
    state = load_weights(weights)
    for net in nets:
        mine = {k: p for k, p in net.named_parameters() if p.requires_grad}; assert set(mine) == set(state), "these weights belong to another reader"
        with torch.no_grad():
            for k, p in mine.items(): p.copy_(state[k])


def read(folder, weights, texts, group, tokens=8192, keep=24, devs=None, kinds=("alone", "group"), split=1):
    """Log-probabilities, passages x 18, for every passage read alone and read with the others of its group. weights: one file, or several to average.
    split: GPUs that share one copy of a packed model. While one works on a batch, the next one can start another."""
    devs = devs or [f"cuda:{g}" for g in range(torch.cuda.device_count())]; group = np.asarray(group); weights = [weights] if isinstance(weights, str) else list(weights)
    tok = AutoTokenizer.from_pretrained(folder); lay, X, packed = G.Layout(tok), G.tokenise(tok, texts), K.is_packed(folder)
    if not packed: T.KEEP, T.RANK = keep, T.rank_of(load_weights(weights[0]))
    nets = [K.Packed(folder, weights[0], devs[g:g + split]) for g in range(0, len(devs), split)] if packed else [T.Reader(folder).to(d).eval() for d in devs]
    plans = {"alone": [np.array([i]) for i in range(len(texts))], "group": pieces(group)}; out = {}
    for w, kind in ((w, kind) for w in weights for kind in kinds):
        if kind == kinds[0]: [net.learned(w) for net in nets] if packed else learned(nets, w)
        plan = plans[kind]; p = np.full((len(texts), len(V.LABELS)), np.nan, np.float32); todo = [m for s in G.steps([plan], lay.length(X), tokens, 1, np.random.default_rng(0)) for m in s]

        def work(g):
            net = nets[g * len(nets) // len(devs)]
            with torch.no_grad():
                for b in todo[g::len(devs)]:
                    *a, r = lay.arrays(X, b); p[r] = net(*[torch.from_numpy(z).to(devs[g]) for z in a]).float().log_softmax(-1).cpu().numpy()
        list(ThreadPoolExecutor(len(devs)).map(work, range(len(devs)))); assert np.isfinite(p).all(); out[kind] = out.get(kind, 0) + p / len(weights)
    del nets; gc.collect(); torch.cuda.empty_cache()
    return out


def imitate(folder, weights, words, texts, tokens=4096, devs=None, split=1):
    """What an imitator thinks: log-probabilities, passages x 18, and its evidence, word pieces x 18: how much better each author explains a word
    than the average author. The evidence of passage i begins at start[i]. split: see read()."""
    import imitator as I
    devs = devs or [f"cuda:{g}" for g in range(torch.cuda.device_count())]; tok = AutoTokenizer.from_pretrained(folder); X, end = G.tokenise(tok, texts, G.LONGEST), G.Layout(tok).end
    nets = [I.trained(folder, weights, words, devs[g:g + split]) for g in range(0, len(devs), split)]; out, found, todo = np.full((len(X), len(V.LABELS)), np.nan, np.float32), {}, [b for m in I.plan(X, np.arange(len(X)), tokens) for b in m]

    def work(g):
        for rows in todo[g::len(devs)]: I.read(nets[g * len(nets) // len(devs)], X, rows, end, out, found)
    list(ThreadPoolExecutor(len(devs)).map(work, range(len(devs)))); assert np.isfinite(out).all(); del nets; gc.collect(); torch.cuda.empty_cache()
    return {"alone": out, "words": np.concatenate([found[i] for i in range(len(X))]), "start": np.r_[0, np.cumsum([len(x) for x in X])]}


def guess_groups(texts, background, threshold):
    W = R.topic_vectors(texts, background)
    return R.link(np.asarray((W @ W.T).todense()), threshold)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("query", "base", "out"): a.add_argument("--" + k, required=True)
    a.add_argument("--weights", nargs="+", required=True); a.add_argument("--kinds", nargs="+", default=["alone", "group"], help="how a reader reads: every passage alone, and with the others of its group")
    a.add_argument("--groups"); a.add_argument("--words"); a.add_argument("--keep", type=int, default=24); a.add_argument("--tokens", type=int, default=0); a.add_argument("--split", type=int, default=1); a = a.parse_args(); t = time.time()
    q = pd.read_csv(a.query, dtype={"id": str}); texts, note = q["text"].fillna("").astype(str).tolist(), "read alone"; assert a.groups or a.words, "a reader needs --groups, an imitator --words"
    if a.words: out = imitate(a.base, a.weights[0], a.words, texts, a.tokens or 4096, split=a.split)
    else: group = np.load(a.groups); assert len(group) == len(q), "one group number per passage"; note = f"{len(pieces(group))} readings"; out = read(a.base, a.weights, texts, group, a.tokens or 8192, a.keep, kinds=a.kinds, split=a.split)
    np.savez_compressed(a.out, ids=q["id"].to_numpy(dtype="U"), labels=np.array(V.LABELS), seconds=time.time() - t, **out)
    print(f"[own model] {os.path.basename(os.path.dirname(a.weights[0]))} {[os.path.basename(w) for w in a.weights]}: {len(q)} passages, {note}, {time.time() - t:.0f} s", flush=True)

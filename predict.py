"""Runs trained readers on unseen passages, offline: guess the prompt groups, read each group, average the readers."""
import gc, glob, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from transformers import AutoTokenizer

import groups as G
import grouping as R
import reader as T
import validate as V


def base(name):
    """Folder of the original model among the notebook's inputs, e.g. base("4b-base")."""
    hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if name in p]
    assert hits, f"model {name} is not attached"
    return sorted(hits)[0]


def read(folder, weights, texts, group, tokens=8192, keep=24, devs=None):
    """Log-probabilities, passages x 18, for every passage read alone and read with the others of its group."""
    T.KEEP = keep; devs = devs or [f"cuda:{g}" for g in range(torch.cuda.device_count())]
    tok = AutoTokenizer.from_pretrained(folder); lay, X = G.Layout(tok), G.tokenise(tok, texts); state = torch.load(weights, map_location="cpu"); nets = []
    for d in devs:
        net = T.Reader(folder); mine = {k: p for k, p in net.named_parameters() if p.requires_grad}
        assert set(mine) == set(state), "these weights belong to another reader"
        with torch.no_grad():
            for k, p in mine.items(): p.copy_(state[k])
        nets.append(net.to(d).eval())
    rows = np.arange(len(texts)); plans = {"alone": [np.array([i]) for i in rows], "group": [rows[group == g] for g in np.unique(group)]}; out = {}
    for kind, plan in plans.items():
        p = np.full((len(texts), len(V.LABELS)), np.nan, np.float32); todo = [m for s in G.steps([plan], lay.length(X), tokens, 1, np.random.default_rng(0)) for m in s]

        def work(g):
            with torch.no_grad():
                for b in todo[g::len(devs)]:
                    *a, r = lay.arrays(X, b); p[r] = nets[g](*[torch.from_numpy(z).to(devs[g]) for z in a]).float().log_softmax(-1).cpu().numpy()
        list(ThreadPoolExecutor(len(devs)).map(work, range(len(devs)))); assert np.isfinite(p).all(); out[kind] = p
    del nets, net; gc.collect(); torch.cuda.empty_cache()
    return out


def guess_groups(texts, background, threshold):
    W = R.topic_vectors(texts, background)
    return R.link(np.asarray((W @ W.T).todense()), threshold)

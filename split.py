"""A large frozen model on two GPUs, used as a pipeline: while the second GPU works on one batch, the first one starts the next.

For public models that do not fit on one T4 in 16-bit numbers (Qwen3-14B, Qwen3-Embedding-8B). They read from left to right, so
padding behind a text changes nothing before it, and no mask is needed.

    m = Split("Qwen/Qwen3-14B-Base", keep=28)                       # a folder or a name on the Hugging Face hub
    m.version("fold0", "…/fold0/adapter_model.safetensors", 2.0)    # trained LoRA parts, any number of them
    m.use("fold0"); out = m.read(seqs, last)                        # seqs: lists of word pieces; see last() below
"""
import json, os, queue, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

import reader as T


class Versions(nn.Module):
    """A frozen layer with the trained parts of several versions of the model. `now` names the one in use (None: the original)."""
    now = None

    def __init__(self, base):
        super().__init__(); self.base, self.parts = base, {}

    def forward(self, x):
        out = self.base(x)
        if Versions.now is None: return out
        a, b, scale = self.parts[Versions.now]; return out + scale * F.linear(F.linear(x, a), b)


def files(name, keep):
    """The folder of a model and the file of every tensor that its first `keep` layers need. From the hub, only those files are fetched."""
    short = lambda k: k.removeprefix("model."); need = lambda k: short(k).startswith(("embed_tokens.", "norm.")) or (short(k).startswith("layers.") and int(short(k).split(".")[1]) < keep)
    if os.path.isdir(name):
        return name, {k: f for f in sorted(os.listdir(name)) if f.endswith(".safetensors") for k in safe_open(os.path.join(name, f), "pt").keys() if need(k)}
    from huggingface_hub import hf_hub_download, list_repo_files
    for f in list_repo_files(name):
        if f.endswith((".json", ".txt")) and "/" not in f: folder = os.path.dirname(hf_hub_download(name, f))
    where = {k: f for k, f in json.load(open(os.path.join(folder, "model.safetensors.index.json")))["weight_map"].items() if need(k)}
    jobs = [threading.Thread(target=hf_hub_download, args=(name, f)) for f in sorted(set(where.values()))]; [j.start() for j in jobs]; [j.join() for j in jobs]
    return folder, where


def warm(path, readers=16, block=16 << 20):
    """Reads a file once in large blocks, many at a time, so that it is in memory afterwards. The input folder of a Kaggle notebook is a network drive. On a slow
    day one reader got so little out of it that a model of 15 GB was not loaded after 25 minutes."""
    def piece(at):
        with open(path, "rb") as f: f.seek(at); return len(f.read(block))
    with ThreadPoolExecutor(readers) as pool: return sum(pool.map(piece, range(0, os.path.getsize(path), block)))


class Split:
    def __init__(self, name, keep=None, devs=None):
        self.devs = [torch.device(d) for d in devs or [f"cuda:{g}" for g in range(min(2, torch.cuda.device_count()))]]; first, last = self.devs[0], self.devs[-1]
        cfg = AutoConfig.from_pretrained(name); keep = keep or cfg.num_hidden_layers; self.folder, where = files(name, keep); dtype = torch.float16 if first.type == "cuda" else torch.float32
        cfg.num_hidden_layers = keep; cfg.layer_types = (getattr(cfg, "layer_types", None) or ["full_attention"] * keep)[:keep]; self.half = keep // 2; self.dtype = dtype
        with torch.device("meta"): self.lm = AutoModel.from_config(cfg, dtype=dtype, attn_implementation="sdpa")
        for f in sorted(set(where.values())):
            warm(os.path.join(self.folder, f))
            with safe_open(os.path.join(self.folder, f), "pt") as z:
                for k in (k for k, g in where.items() if g == f):
                    path = k.removeprefix("model."); front = path.startswith("embed") or (path.startswith("layers.") and int(path.split(".")[1]) < self.half); mod, leaf = path.rpartition(".")[::2]
                    setattr(self.lm.get_submodule(mod), leaf, nn.Parameter(z.get_tensor(k).to(first if front else last).to(dtype), requires_grad=False))
        self.lm.rotary_emb = type(self.lm.rotary_emb)(config=cfg).to(first); T.fused_norms(self.lm).eval(); missing = [k for k, p in self.lm.named_parameters() if p.is_meta]; assert not missing, missing[:3]
        self.tok = AutoTokenizer.from_pretrained(self.folder); Versions.now = None

    def version(self, name, file, scale):
        """Adds the LoRA parts of a file in peft's format. Returns its other tensors, such as a trained head."""
        with safe_open(file, "pt") as z: state = {k: z.get_tensor(k) for k in z.keys()}
        for k in sorted(k for k in state if ".lora_A." in k):
            path = k.split(".lora_A.")[0].removeprefix("base_model.model.").removeprefix("model."); mod, leaf = path.rpartition(".")[::2]; parent = self.lm.get_submodule(mod); layer = getattr(parent, leaf)
            if not isinstance(layer, Versions): layer = Versions(layer); setattr(parent, leaf, layer)
            d = layer.base.weight.device; layer.parts[name] = (state.pop(k).to(d, self.dtype), state.pop(k.replace(".lora_A.", ".lora_B.")).to(d, self.dtype), scale)
        assert not [k for k in state if ".lora_" in k]; return state

    def use(self, name):
        Versions.now = name

    def merge(self, names):
        """The mean of these versions becomes part of the weights, which reads faster. The model cannot go back after that."""
        with torch.no_grad():
            for m in [m for m in self.lm.modules() if isinstance(m, Versions)]:
                w = m.base.weight; w.data = (w.data.float() + sum(b.float() @ a.float() * s for a, b, s in (m.parts[n] for n in names)) / len(names)).to(self.dtype); m.parts = {}
        Versions.now = None

    def read(self, seqs, take, tokens=6144):
        """Reads lists of word pieces in batches of about this many. take(x, rows): what to keep of the last states x of the sequences `rows`, one line each."""
        order, todo, out, ready, wrong = sorted(range(len(seqs)), key=lambda i: len(seqs[i])), [], None, queue.Queue(3), []; first, last = self.devs[0], self.devs[-1]
        while order: n = max(1, tokens // len(seqs[order[-1]])); todo.append(order[-n:]); order = order[:-n]

        def through(layers, x, pos, turn):
            for layer in layers: x = layer(x, attention_mask=None, position_ids=pos, position_embeddings=turn); x = x[0] if isinstance(x, tuple) else x
            return x

        @torch.inference_mode()
        def front():
            try:
                for rows in todo:
                    L = max(len(seqs[i]) for i in rows); ids = torch.zeros((len(rows), L), dtype=torch.long)
                    for r, i in enumerate(rows): ids[r, :len(seqs[i])] = torch.as_tensor(seqs[i])
                    x, pos = self.lm.embed_tokens(ids.to(first)), torch.arange(L, device=first)[None]; turn = self.lm.rotary_emb(x, pos); x = through(self.lm.layers[:self.half], x, pos, turn)
                    ready.put((rows, x.to(last), pos.to(last), tuple(t.to(last) for t in turn)))
            except Exception as e: wrong.append(e)
            ready.put(None)
        worker = threading.Thread(target=front, daemon=True); worker.start()
        with torch.inference_mode():
            while (job := ready.get()) is not None:
                rows, x, pos, turn = job; got = take(self.lm.norm(through(self.lm.layers[self.half:], x, pos, turn)), rows).float().cpu().numpy(); out = np.full((len(seqs), got.shape[1]), np.nan, np.float32) if out is None else out; out[rows] = got
        worker.join()
        if wrong: raise wrong[0]
        assert np.isfinite(out).all(); return out


def closed(tok, texts):
    """Word pieces of texts for Qwen3-Embedding. Each ends with the end token, whose state describes the text."""
    end = tok("hello")["input_ids"][-1]; end = end if end != tok("hello", add_special_tokens=False)["input_ids"][-1] else tok.eos_token_id
    return [x if x and x[-1] == end else x + [end] for x in tok(texts)["input_ids"]]


def last(seqs):
    """For read(): the state of the last word piece, scaled to length one. This is how Qwen3-Embedding describes a text."""
    return lambda x, rows: F.normalize(x[torch.arange(len(rows), device=x.device), torch.as_tensor([len(seqs[i]) - 1 for i in rows], device=x.device)].float(), dim=-1)


def head(seqs, skip, weight):
    """For read(): log-probabilities from a linear head on the mean state of a sequence, without its first skip[i] word pieces."""
    def take(x, rows):
        at, d = torch.arange(x.shape[1], device=x.device)[None], x.device; own = (at >= torch.as_tensor([skip[i] for i in rows], device=d)[:, None]) & (at < torch.as_tensor([len(seqs[i]) for i in rows], device=d)[:, None])
        return F.linear((x.float() * own[..., None]).sum(1) / own.sum(1, keepdim=True), weight.to(d, torch.float32)).log_softmax(-1)
    return take

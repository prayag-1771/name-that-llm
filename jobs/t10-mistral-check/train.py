"""Mistral Small 24B for my readers, checked on a free CPU: does its tokenizer behave, does training fit on a TPU, and do the first eight layers in 8 bits follow the original?"""
import json, os, subprocess, sys, time
import numpy as np
import torch
import transformers.models.mistral.modeling_mistral as M
from safetensors import safe_open
from transformers import AutoConfig

import groups as G
import packed as K
import qwen3_jax as Q
import reader_jax as J
import resumable
import validate as V

t0, N, OUT = time.time(), J.KEEP, "/tmp/packed"; say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); run, num = resumable.Run(), torch.from_numpy

# ---- memory of one training step on eight chips, compiled without weights
here = os.path.dirname(os.path.abspath(J.__file__)); clean = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "JAX_PLATFORMS")}
for split, tokens, length in ((4, 8192, 512), (4, 8192, 1664), (4, 2048, 512)):
    r = subprocess.run([sys.executable, os.path.join(here, "fit.py"), "mistral-24b", str(split), "40", str(tokens), str(length)], capture_output=True, text=True, env=clean | {"PYTHONPATH": here}); say(r.stdout.strip() or r.stderr[-900:])

# ---- tokenizer
real = J.fetch(J.MODEL, N); say("downloaded", round(sum(os.path.getsize(os.path.join(real, x)) for x in os.listdir(real)) / 1e9, 1), "GB"); tok = G.tokenizer(real)
_, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); whole, X, lay = G.tokenise(tok, text, 10**6), G.tokenise(tok, text), G.Layout(tok)
say(type(tok).__name__, "| tags", [tok.decode(t) for t in lay.tags], [len(t) for t in lay.tags], "| end", lay.end, tok.convert_ids_to_tokens(int(lay.end)))
say("texts that come back unchanged:", np.mean([tok.decode(x).strip() == t.strip() for x, t in zip(whole, text)]), "| tokens per word", round(sum(map(len, whole)) / sum(len(t.split()) for t in text), 3), "| cut at 384:", np.mean([len(x) > 384 for x in whole]))
assert len({len(t) for t in lay.tags}) == 1 and isinstance(int(lay.end), int); print(tok.convert_ids_to_tokens(whole[0][:25].tolist()))

# ---- the first layers
Q.pack(real, OUT, N); batch = [np.array([0, 5]), np.array([900]), np.array([2000, 2001])]; ids, mask, *_ = lay.arrays([x[:90] for x in X], batch); T = ids.shape[1]; ids, mask = num(ids), num(mask)
c = AutoConfig.from_pretrained(real); c._attn_implementation = "eager"; where = json.load(open(os.path.join(real, "model.safetensors.index.json")))["weight_map"]
get = lambda k: safe_open(os.path.join(real, where["model." + k]), "pt").get_tensor("model." + k).float(); theirs = get("embed_tokens.weight")[ids]
files = {f[:-4]: np.load(os.path.join(OUT, f), mmap_mode="r") for f in os.listdir(OUT) if f.endswith(".npy")}; mine = num(np.array(files["emb"][ids.numpy()], np.float32)); say("word vectors, largest difference", float((mine - theirs).abs().max()))
lm = K.Layers.__new__(K.Layers); lm.cfg, lm.scale = json.load(open(os.path.join(OUT, "config.json"))), 2.0; see = mask[:, None, None, :].bool(); D, theta = lm.cfg["head_dim"], lm.cfg.get("rope_theta") or lm.cfg["rope_parameters"]["rope_theta"]
ang = torch.arange(T)[:, None] / theta ** (torch.arange(0, D, 2) / D); ang = torch.cat([ang, ang], -1); at = (ang.cos()[None], ang.sin()[None]); low = torch.zeros(len(ids), 1, T, T).masked_fill(~see, torch.finfo(torch.float32).min); say("rope", theta)
for i in range(N):
    with torch.no_grad():
        with torch.device("meta"): layer = M.MistralDecoderLayer(c, i)
        layer.load_state_dict({k: get(f"layers.{i}.{k}") for k in layer.state_dict()}, strict=True, assign=True)
        theirs = layer(theirs, position_embeddings=at, attention_mask=low); theirs = theirs[0] if isinstance(theirs, tuple) else theirs; del layer; p = {k: num(np.array(files[k][i], np.float32)) for k in ("n1", "n2")} | {"turn": True}
        for k in K.BIG[:7]: w = num(np.array(files[k][i])); p[k] = (w, num(np.array(files[k + "_size"][i][0], np.float32)), torch.zeros(w.shape[0], 1), torch.zeros(1, w.shape[1]))
        mine = lm.layer(mine, p, see, *(a[:, :, None] for a in at)); a, b = mine[mask.bool()].double(), theirs[mask.bool()].double(); s = torch.nn.functional.cosine_similarity(a, b)
    say(f"layer {i + 1}: similarity at least {s.min():.5f}, average {s.mean():.5f}; largest state {b.abs().max():.0f}"); assert s.mean() > 0.99, "the versions differ"
print("MATCH"); run.finish()

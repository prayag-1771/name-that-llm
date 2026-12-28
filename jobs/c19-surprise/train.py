"""How surprising is every word? A view of a passage that does not depend on what it is about.

Small public language models read each passage and guess the next word. For every word three numbers are kept: how surprised the
model was, how open the choice was at that point, and at which place of its list the word stood. Authors differ in how often they
pick the expected word. study.py learns the 18 authors from these numbers alone.

The models are never stored: their weights go straight from the internet into the memory of the GPU, so a laptop with a full disk
and a 4 GB card is enough. The work is cut into pieces of 3,000 passages. After an interruption it goes on with the next piece.
"""
import json, os, re, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import hf_hub_url
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import groups as G
import resumable

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
MODELS = env("MODELS", "openai-community/gpt2,HuggingFaceTB/SmolLM2-360M,Qwen/Qwen2.5-0.5B,EleutherAI/pythia-410m,Qwen/Qwen3-0.6B-Base").split(",")
PART, TOKENS, LONGEST = 3000, env("TOKENS", 1536), 512
TYPE = torch.float16 if env("HALF", 0) else torch.float32  # a GTX 1650 is three times faster in full precision; larger cards are faster in half precision
PIECE = re.compile(r"\w+|[^\w\s]|\n+")
GRID = np.array([25.0, 20.0, 20.0])  # the three numbers are stored in one byte each: root of the surprise, openness, log of the place
run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True); path = lambda *p: os.path.join(run.dir, *p)


def fetch(url, a, b):
    """Bytes a to b of a file on the internet."""
    for attempt in range(40):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == b - a: return r.content
        except requests.RequestException: pass
        time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError("the internet did not answer for a long time")


def load(name):
    """A language model on the GPU, without a copy on the disk."""
    cfg = AutoConfig.from_pretrained(name); url = hf_hub_url(name, "model.safetensors")
    with torch.device("cuda"): net = AutoModelForCausalLM.from_config(cfg, dtype=TYPE, attn_implementation="sdpa").eval().requires_grad_(False)
    n = int.from_bytes(fetch(url, 0, 8), "little"); head = json.loads(fetch(url, 8, 8 + n)); head.pop("__metadata__", None); own, filled = dict(net.named_parameters()), set()
    kinds, prefix = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}, net.base_model_prefix + "."

    def place(k):
        to = next((o for o in (k, prefix + k, k.replace("embed_out.", "lm_head.")) if o in own), None)
        if to is None: return
        a, b = head[k]["data_offsets"]; raw = b"".join(fetch(url, 8 + n + s, 8 + n + min(s + (16 << 20), b)) for s in range(a, b, 16 << 20))
        own[to].data.copy_(torch.frombuffer(bytearray(raw), dtype=kinds[head[k]["dtype"]]).view(head[k]["shape"])); filled.add(to)
    with ThreadPoolExecutor(4) as t: list(t.map(place, head))
    assert filled == set(own), f"weights missing: {sorted(set(own) - filled)[:5]}"
    return net


@torch.inference_mode()
def look(net, ids, mask):
    """For every token: how surprising it was, how open the choice was, and the log of its place in the list."""
    h = net.base_model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1][mask[:, 1:].bool()]; t = ids[:, 1:][mask[:, 1:].bool()]; out = []
    for a in range(0, len(h), 384):
        z = net.get_output_embeddings()(h[a:a + 384]).float(); lp = z.log_softmax(-1); own = lp.gather(1, t[a:a + 384, None]); out.append(torch.stack([-own[:, 0], -(lp.exp() * lp).sum(-1), (lp > own).sum(-1).float().log1p()], 1))
    return torch.cat(out).cpu().numpy()


def words(text, spans, x):
    """From tokens to words: the surprise of a word is the sum over its tokens; openness and place are those of its first token."""
    where, pieces = np.full(len(text) + 1, -1), [m.span() for m in PIECE.finditer(text)]
    for k, (a, b) in enumerate(pieces): where[a:b] = k
    k = where[np.maximum(spans[:, 1] - 1, 0)]; ok = k >= 0; k, x = k[ok], x[ok]; out = np.full((len(pieces), 3), np.nan)
    u, first = np.unique(k, return_index=True); out[u] = x[first]; total = np.zeros(len(pieces)); np.add.at(total, k, x[:, 0]); out[u, 0] = total[u]
    for j in range(len(pieces) - 2, -1, -1):  # one token can hold two marks, such as a full stop and a quotation mark
        if np.isnan(out[j, 0]): out[j] = out[j + 1]
    out = np.nan_to_num(out); out[:, 0] = np.sqrt(np.maximum(out[:, 0], 0)); return np.clip(np.round(out * GRID), 0, 255).astype(np.uint8)


def read(net, tok, text):
    """All words of these passages in a row (words x 3, one byte each) and the number of words in every passage."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=LONGEST); start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id if tok.eos_token_id is not None else 0
    X, n, out = e["input_ids"], np.array([len(i) for i in e["input_ids"]]), [None] * len(text); todo = list(np.argsort(-n))
    while todo:
        k = max(1, TOKENS // (n[todo[0]] + 1)); b, todo = todo[:k], todo[k:]; ids = torch.zeros(len(b), n[b[0]] + 1, dtype=torch.long); mask = torch.zeros_like(ids)
        for j, i in enumerate(b): ids[j, :n[i] + 1] = torch.tensor([start, *X[i]]); mask[j, :n[i] + 1] = 1
        x = look(net, ids.cuda(), mask.cuda()); assert np.isfinite(x).all(), "the numbers overflow"
        for i, z in zip(b, np.split(x, np.cumsum(n[b])[:-1])): out[i] = words(text[i], np.array(e["offset_mapping"][i]).reshape(-1, 2), z)
    return np.concatenate(out), np.array([len(o) for o in out])


if __name__ == "__main__":
    d = pd.read_json(G.find("passages.jsonl.gz"), lines=True, dtype=False, convert_dates=False); say(len(d), "passages:", d.groupby("part", sort=False).size().to_dict()); main = int((d["part"] != "pool, more").sum()); text = d["text"].tolist()
    parts = [list(range(0, main, PART)), list(range(main, len(d), PART))]; cut = lambda a: slice(a, min(a + PART, main if a < main else len(d)))
    for turn, starts in enumerate(parts[:env("ROUNDS", 2)]):
        for name in MODELS:
            short = name.split("/")[-1].lower(); todo = [a for a in starts if not run.is_done(f"{short} {a}")]
            if not todo: continue
            t = time.time(); net, tok = load(name), AutoTokenizer.from_pretrained(name); say(name, f"on the GPU after {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            for a in todo:
                t = time.time(); x, n = read(net, tok, text[cut(a)]); np.savez_compressed(path(f"{short}_{a}.npz"), x=x, n=n); run.mark_done(f"{short} {a}")
                say(short, a, f"{len(n) / (time.time() - t):.1f} passages per second, average surprise {np.square(x[:, 0] / GRID[0]).mean():.2f} per word")
                if run.out_of_time() or os.path.exists(path("pause")): run.sync(wait=True); raise SystemExit(0)  # an empty file "pause" in the run folder ends the program here
            del net; torch.cuda.empty_cache()
        say("round", turn + 1, "finished")
    if env("STUDY", 0): import study; os.environ["NTL_READ"] = run.dir; study.main()  # learns the authors from the numbers
    run.finish()

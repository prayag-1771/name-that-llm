"""Do language models that imitate the authors know something the strongest public system does not?

Public models were trained on passages that start with the name of their author ("Model: gpt-5.6-sol"). A passage is read
once under every name of one company; the name that makes it most likely wins. None of them saw a competition passage, so
the 2,699 training passages are an honest test. This part reads the passages, study.py compares with the public system.
"""
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

import groups as G
import resumable
import study
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
SMALL = os.environ.get("NTL_MODEL", "Qwen/Qwen3-4B-Base"); GPUS = torch.cuda.device_count(); DEV = [f"cuda:{i}" for i in range(GPUS)] or ["cpu"]
TAGGED = {"gpt": "ntl_classlm", "claude": "claude_classlm", "gemini": "gemini_classlm"}  # sanpier's model, then two by yurimizuki99
WIDE = {"8B": "atl8_stage1.safetensors", "14B": "atl14_stage1.safetensors"}  # siddhantrajhans' models: one low-rank change and one start vector per author
csv, OOF = os.path.join(resumable.data("name-that-llm"), "train.csv"), G.find("e11b_oof_rows.csv"); ids, text, y, prompts = V.load(csv)
folder = lambda repo: repo if os.path.isdir(repo) else snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])


def worth_reading():
    """Passages of a company, and those the public system partly gives to it."""
    d = pd.read_csv(OOF); at = {i: n for n, i in enumerate(ids)}; row = d["id"].map(at).to_numpy(); p = np.exp(d[["logp__" + m for m in V.LABELS]].to_numpy()); out = {}
    for name, F in study.COMPANY.items():
        share = np.bincount(row, p[:, F].sum(1), len(y)) / np.maximum(np.bincount(row, minlength=len(y)), 1); out[name] = np.flatnonzero((share > 0.01) | np.isin(y, F))[::int(os.environ.get("NTL_EVERY", 1))]
    return out


def tagged(name, dev):
    """Log-probability of every token of a passage under every name of the company: passages x names x tokens."""
    head = json.load(open(G.find(TAGGED[name] + "_head.json")))
    with LOADING: tok, model = AutoTokenizer.from_pretrained(folder(SMALL)), AutoModelForCausalLM.from_pretrained(folder(SMALL), dtype=torch.float16).to(dev).eval()
    change, layers = load_file(G.find(TAGGED[name] + "_adapter.safetensors")), dict(model.named_modules())
    with torch.no_grad():
        for n in {k.rsplit(".", 1)[0] for k in change}:
            w = layers[n].weight; w.copy_((w.float() + head["lora_scale"] * change[n + ".lora_B"].to(dev).float() @ change[n + ".lora_A"].to(dev).float()).to(w.dtype))
    rows = ROWS[name]; X = [tok(text[i], add_special_tokens=False)["input_ids"][:head["max_text_tokens"]] for i in rows]; K = len(head["classes"]); out = np.full((len(rows), K, head["max_text_tokens"]), np.nan, np.float32)
    todo = sorted(((r, c) for r in range(len(rows)) for c in range(K)), key=lambda j: -len(X[j[0]]))
    for a in range(0, len(todo), 16):
        part = todo[a:a + 16]; seq = [head["prefix_ids"][c] + X[r] for r, c in part]; n = max(map(len, seq)); x, mask = torch.zeros(len(part), n, dtype=torch.long), torch.zeros(len(part), n, dtype=torch.long)
        for b, s in enumerate(seq): x[b, :len(s)] = torch.tensor(s); mask[b, :len(s)] = 1
        with torch.no_grad():
            h = model.model(input_ids=x.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
            for b, (r, c) in enumerate(part):
                start, m = len(head["prefix_ids"][c]), len(X[r]); z = model.lm_head(h[b, start - 1:start - 1 + m]).float(); out[r, c, :m] = torch.log_softmax(z, -1).gather(1, x[b, start:start + m, None].to(dev))[:, 0].cpu().numpy()
        if a // 16 % 100 == 0: say(name, f"{a + len(part)}/{len(todo)}")
    np.savez_compressed(os.path.join(run.dir, f"tagged_{name}.npz"), rows=rows, names=[V.LABELS.index(c) for c in head["classes"]], logp=out.astype(np.float16)); del model; torch.cuda.empty_cache(); say(name, "read", len(rows), "passages")


def wide(size):
    """Mean log-probability of a passage under every author of the company, with the authors' own script. Stops in time and keeps what is done."""
    work, call = "/tmp/wide", []; os.makedirs(work, exist_ok=True); names = list(TAGGED)
    for name in names: np.save(f"{work}/{name}_rows.npy", ROWS[name]); call += ["--job", f"{work}/{name}_rows.npy:{','.join(map(str, study.COMPANY[name]))}:{work}/{name}.npy"]
    subprocess.run([sys.executable, "-u", G.find("atlas_member2.py"), csv, folder(f"Qwen/Qwen3-{size}-Base"), G.find(WIDE[size]), *call, "--budget", str(int(run.deadline - time.time() - 120)), *(["--emb_cpu"] if size == "14B" else [])], check=True)
    out = {}
    for name in names:
        if os.path.exists(f"{work}/{name}.npy"): z = np.load(f"{work}/{name}.npy"); ok = np.isfinite(z).all(1); out[name], out[name + "_rows"] = z[ok], ROWS[name][ok]
    np.savez_compressed(os.path.join(run.dir, f"wide_{size}.npz"), **out); say(size, "read", {n: len(out[n]) for n in names if n in out}, "passages")


ROWS, LOADING, DONE = worth_reading(), threading.Lock(), []; say("passages to read:", {k: len(v) for k, v in ROWS.items()}, "on", DEV); folder(SMALL); todo = [n for n in TAGGED if not run.is_done(n)]


def work(dev):
    while todo: n = todo.pop(0); tagged(n, dev); DONE.append(n)


list(ThreadPoolExecutor(len(DEV)).map(work, DEV))
for n in DONE: run.mark_done(n)
study.report(run.dir, csv, OOF)
for size in filter(None, os.environ.get("NTL_WIDE", "8B").split(",")):
    left = (run.deadline - time.time()) / 60
    if run.is_done(size): continue
    if GPUS < 2 or left < 25: say(size, f"left out: it needs two GPUs and more than the {left:.0f} minutes that are left"); continue
    wide(size); run.mark_done(size); study.report(run.dir, csv, OOF)
run.finish()

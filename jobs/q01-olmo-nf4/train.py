"""Makes a 4-bit copy of Olmo-3.1-32B-Instruct, so that the public OLMo reader fits on two T4 GPUs.

It works file by file on a free CPU session, so the 64 GB model never has to fit on the disk or in memory.
The copy has the format in which bitsandbytes itself saves a model (NF4, blocks of 64). That is checked first on a tiny model.
"""
import json, os, shutil, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"], check=True)
import bitsandbytes as bnb
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import resumable

MODEL, FOLDER = "allenai/Olmo-3.1-32B-Instruct", "ntl-prequant-olmo"  # the folder name for which the public notebook looks
NF4 = lambda: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def pack(name, w):
    """One original tensor as bitsandbytes would save it. Only the large matrices inside the layers go down to 4 bits."""
    if not (".layers." in name and name.endswith("_proj.weight")): return {name: w.to(torch.float16).contiguous()}
    q, state = bnb.functional.quantize_4bit(w.to(torch.float16).float(), blocksize=64, quant_type="nf4"); state.dtype = torch.float16
    return {name: q.contiguous(), **{f"{name}.{k}": v.contiguous() for k, v in state.as_dict(packed=True).items()}}


def convert(files, get, out, done=lambda f: False, mark=lambda f: None, aside=None):
    """files: names of the original weight files; get(name): local path. The output layer is not needed by a reader and is set aside."""
    os.makedirs(out, exist_ok=True)
    for f in files:
        if done(f): continue
        src, t, new = get(f), time.time(), {}
        with safe_open(src, "pt") as s:
            for k in s.keys():
                if k.startswith("lm_head."):
                    if aside: torch.save(s.get_tensor(k).to(torch.float16), aside)
                else: new.update(pack(k, s.get_tensor(k)))
        if new: save_file(new, os.path.join(out, f), metadata={"format": "pt"})
        size = sum(v.nbytes for v in new.values()); del new; mark(f); say(f, f"{os.path.getsize(src) / 1e9:.2f} GB to {size / 1e9:.2f} GB in {time.time() - t:.0f} s")
        if not src.startswith("/tmp/tiny"): os.remove(src)
    where, total = {}, 0
    for f in sorted(x for x in os.listdir(out) if x.endswith(".safetensors")):
        with safe_open(os.path.join(out, f), "pt") as s: where.update({k: f for k in s.keys()})
        total += os.path.getsize(os.path.join(out, f))
    json.dump({"metadata": {"total_size": total}, "weight_map": where}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1); return total


def configure(cfg, out):
    cfg.quantization_config, cfg.dtype = NF4(), torch.float16; cfg.save_pretrained(out)


def check_on_tiny():
    """The same small model, reduced by this file and by the library itself, must give identical weights and answers."""
    cfg = AutoConfig.from_pretrained(MODEL); cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size, cfg.vocab_size = 2, 256, 4, 2, 512, 1000
    cfg.layer_types = cfg.layer_types[-2:]; cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id = 0, None, 1; torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg).to(torch.float16).save_pretrained("/tmp/tiny")
    convert(["model.safetensors"], lambda f: "/tmp/tiny/" + f, "/tmp/tiny-mine"); configure(cfg, "/tmp/tiny-mine")
    cfg = AutoConfig.from_pretrained("/tmp/tiny"); mine = AutoModel.from_pretrained("/tmp/tiny-mine", device_map="cpu"); theirs = AutoModel.from_pretrained("/tmp/tiny", config=cfg, quantization_config=NF4(), dtype=torch.float16, device_map="cpu")
    full = AutoModel.from_pretrained("/tmp/tiny", dtype=torch.float32); a, b = mine.state_dict(), theirs.state_dict(); assert a.keys() == b.keys(), (sorted(set(a) ^ set(b))[:6])
    for k in a: assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]), f"{k}: {a[k].dtype} {tuple(a[k].shape)} against {b[k].dtype} {tuple(b[k].shape)}"
    ids = torch.randint(2, 1000, (2, 40))
    with torch.no_grad(): x, y, z = (m(input_ids=ids).last_hidden_state.float() for m in (mine, theirs, full))
    assert torch.equal(x, y); say(f"tiny model: {len(a)} saved tensors and all answers equal the library's own; similarity to full precision {torch.cosine_similarity(x.flatten(), z.flatten(), 0):.4f}")


say("bitsandbytes", bnb.__version__, "torch", torch.__version__, "free disk GB", {p: round(shutil.disk_usage(p).free / 1e9) for p in ("/tmp", "/kaggle/working")})
check_on_tiny()
out, head = os.path.join(run.dir, FOLDER), "/tmp/head.pt"; index = json.load(open(hf_hub_download(MODEL, "model.safetensors.index.json")))["weight_map"]; files = sorted(set(index.values()))
total = convert(files, lambda f: hf_hub_download(MODEL, f, local_dir="/tmp/original"), out, run.is_done, run.mark_done, head)
configure(AutoConfig.from_pretrained(MODEL), out); tok = AutoTokenizer.from_pretrained(MODEL); tok.save_pretrained(out); say(f"copy complete, {total / 1e9:.2f} GB")
if not os.path.exists(head):  # only after a restart
    with safe_open(hf_hub_download(MODEL, index["lm_head.weight"], local_dir="/tmp/original"), "pt") as s: torch.save(s.get_tensor("lm_head.weight").to(torch.float16), head)
model = AutoModel.from_pretrained(out, device_map="cpu"); say("loaded")
with torch.no_grad(): h = model(input_ids=tok("The capital of France is", return_tensors="pt").input_ids).last_hidden_state[0, -1].float()
best = [tok.decode([i]) for i in (torch.load(head).float() @ h).topk(5).indices.tolist()]; say("The capital of France is ...", best); assert "Paris" in " ".join(best), "the copy does not speak sensibly"
run.finish()

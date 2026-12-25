"""Do texts about the same topic as a passage help to name its author? Measured with a trained encoder's features."""
import os, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

import groups as G
import resumable
import topic_study as T
import validate as V

run, t0 = resumable.Run(), time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
SMOKE, C, name = int(os.environ.get("NTL_SMOKE", 0)), len(V.LABELS), "answerdotai/ModernBERT-base"
_, text, z, prompt = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv"))
p = pd.read_parquet(G.find("ntl_open_pool.parquet"), columns=["id", "text", "model", "n_words", "prompt_canon", "source_dataset"]); sim = pd.read_parquet(G.find("overlap.parquet"))
assert (sim["id"].to_numpy() == p["id"].to_numpy()).all(), "audit file does not match this pool version"
p["sim"], p["topic"] = sim["sim"].to_numpy(), sim["train_prompt"].to_numpy()
near = p[(p["sim"] >= 0.2) & p["n_words"].between(30, 300) & p["model"].isin(V.LABELS)].sort_values("sim", ascending=False).drop_duplicates("text")
if SMOKE: near = near.iloc[::max(1, len(near) // SMOKE)]
say(len(near), "pool passages on the topics of", near["topic"].nunique(), "training prompts;", near["prompt_canon"].nunique(), "different pool prompts")
print(near.groupby("source_dataset").agg(rows=("sim", "size"), prompts=("prompt_canon", "nunique")).sort_values("rows", ascending=False).head(25).to_string())


class Net(nn.Module):
    def __init__(self):
        super().__init__(); cfg = AutoConfig.from_pretrained(name)
        if hasattr(cfg, "reference_compile"): cfg.reference_compile = False
        self.enc = AutoModel.from_config(cfg).float(); d = cfg.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, C))

    def forward(self, ids, mask):
        h, m = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float(), mask.unsqueeze(-1).float(); h = (h * m).sum(1) / m.sum(1)
        return h, self.head(h).log_softmax(-1)


dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(name)
net = Net(); net.load_state_dict({k: v.float() for k, v in torch.load(G.find("stage1.pt"), map_location="cpu").items()}); net.to(dev).eval()
everything = text + near["text"].tolist(); X = [x for x in tok(everything, truncation=True, max_length=384)["input_ids"]]
order = np.concatenate([np.arange(len(text)), len(text) + np.arange(len(near))]); BLOCK = 1024  # training passages first, then the closest topics first
st = run.load() or {"done": 0, "h": np.zeros((len(X), 768), np.float16), "l": np.zeros((len(X), C), np.float32)}
with torch.inference_mode():
    while st["done"] < len(order):
        b = order[st["done"]:st["done"] + BLOCK]; b = b[np.argsort([len(X[i]) for i in b])]
        for a in range(0, len(b), 32):
            i = b[a:a + 32]; n = max(len(X[j]) for j in i); ids = torch.full((len(i), n), tok.pad_token_id); mask = torch.zeros((len(i), n), dtype=torch.long)
            for r, j in enumerate(i): ids[r, :len(X[j])] = torch.tensor(X[j]); mask[r, :len(X[j])] = 1
            h, l = net(ids.to(dev), mask.to(dev)); st["h"][i], st["l"][i] = h.cpu().numpy(), l.cpu().numpy()
        st["done"] += len(b); say(st["done"], "of", len(order), "passages read")
        if st["done"] == len(text) or len(text) - BLOCK < st["done"] <= len(text): say("stage 1 on the training passages:", round(V.bacc(z[:st["done"]], st["l"][:st["done"]].argmax(1)), 4))
        if run.out_of_time(): run.pause(st)
        if run.should_save(): run.save(st)
n, H, L = len(text), st["h"].astype(np.float32), st["l"]
y = near["model"].map(V.LABELS.index).to_numpy(); topic = near["topic"].to_numpy()
np.savez_compressed(os.path.join(run.dir, "features.npz"), h=st["h"], l=L, y=y, topic=topic.astype(str), sim=near["sim"].to_numpy(np.float32), id=near["id"].to_numpy().astype(str), source=near["source_dataset"].to_numpy().astype(str), pool_prompt=pd.factorize(near["prompt_canon"])[0])
say("stage 1 on the pool passages (never seen in training):", round(V.bacc(y, L[n:].argmax(1)), 4))
P = T.study(H[n:], L[n:], y, topic, H[:n], L[:n], z, prompt); np.savez_compressed(os.path.join(run.dir, "scores.npz"), **{k: v.astype(np.float32) for k, v in P.items()})
say("done"); run.finish()

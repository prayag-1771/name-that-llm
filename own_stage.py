# My own models, mixed into the blend one after the other. One that fails, takes too long or would start too late is left out.
# build_submission.py puts this stage behind the pair reader of the public notebook and fills in OWN. The names in capitals that are not defined here come from there.
import glob, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

OWN = json.loads("@OWN@")
for _r in OWN["readers"]:
    _words = [_r["words"]] if "words" in _r else []  # an imitator also needs its word habits
    _hits = [sorted(glob.glob(f"/kaggle/input/**/{_r['from']}/**/{w}", recursive=True)) for w in _r["weights"] + _words]; assert all(_hits), f"weights not attached: {_r}"
    _r["weights"], _r["kind"], _r["how"] = [h[0] for h in _hits[:len(_r["weights"])]], "alone" if _words else "group", ["--words", _hits[-1][0]] if _words else ["--kinds", "group"]
    _r["base"] = str(MOUNTS[_r["base"]]) if _r["base"] in MOUNTS else sorted(glob.glob(f"/kaggle/input/**/{_r['base']}", recursive=True))[0]
    print("own model", _r["name"], _r["weights"], _r["base"])


def own_mix(lp, names, table, group, work, strict=False):
    """lp: what the blend thinks, passages x 18, its columns in the order of names. Returns the new blend in the same order, and the answers of
    each of my models. strict: an error ends the notebook. That is for the check run; in the scored run the blend stays as it was."""
    os.makedirs(work, exist_ok=True); q, g = f"{work}/query.csv", f"{work}/groups.npy"; table[["id", "text"]].to_csv(q, index=False); np.save(g, np.asarray(group))
    sys.path.insert(0, "own")
    try:
        from stack import mixed
        from validate import LABELS
    finally:
        sys.path.remove("own")
    norm = lambda a: a - np.logaddexp.reduce(a, 1, keepdims=True); order = [list(names).index(m) for m in LABELS]; blend, seen = norm(np.asarray(lp, np.float64)[:, order]), {}
    for r in OWN["readers"]:
        hours, out = (time.monotonic() - NOTEBOOK_STARTED) / 3600, f"{work}/{r['name']}.npz"
        try:
            if hours > OWN["latest_start_h"]:
                raise RuntimeError(f"{hours:.2f} h used already")
            subprocess.run([sys.executable, "-u", "own/predict.py", "--query", q, "--groups", g, "--base", r["base"], "--weights", *r["weights"], *r["how"], "--out", out], check=True,
                           timeout=60 * OWN["most_minutes"], env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
            z = np.load(out, allow_pickle=False)
            assert z["ids"].astype(str).tolist() == table.id.astype(str).tolist() and z["labels"].astype(str).tolist() == list(LABELS), "rows or classes differ"
            own = z[r["kind"]].astype(np.float64); assert np.isfinite(own).all() and own.shape == blend.shape
            new = norm(mixed(blend, own, r["share"], r["inside"])); assert np.isfinite(new).all()
            print(f"own model {r['name']}: started after {hours:.2f} h, took {float(z['seconds']):.0f} s, gives the answer of the blend on {np.mean(own.argmax(1) == blend.argmax(1)):.3f} of the rows;",
                  f"share {r['share']} and weight {r['inside']} inside companies change {int((new.argmax(1) != blend.argmax(1)).sum())} / {len(new)} decisions", flush=True)
            blend, seen[r["name"]] = new, np.array(LABELS)[own.argmax(1)]
        except Exception as e:
            if strict:
                raise
            print("OWN MODEL SKIPPED", r["name"], repr(e), flush=True)
    back = np.empty_like(blend); back[:, order] = blend
    return back, seen


if FAST_COMMIT:  # the same steps on training passages, on top of a blend that knows nothing
    _t = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}); _t = _t[_t.prompt_id.isin(sorted(_t.prompt_id.unique())[:12])].groupby("prompt_id").head(3).reset_index(drop=True)
    _new, _seen = own_mix(np.zeros((len(_t), 18)), VALID_LABELS, _t, np.unique(_t.prompt_id, return_inverse=True)[1], "/kaggle/temp/own-check", strict=True)
    for _name, _answers in {**_seen, "all of them mixed": np.array(VALID_LABELS)[_new.argmax(1)]}.items():
        _right = float(np.mean(_answers == _t.model.to_numpy())); print(f"own model check: {_name} right on {_right:.3f} of {len(_t)} training passages", flush=True); assert _right > 0.35
else:
    _table = pd.read_csv(os.path.join(DATA, "test.csv"), dtype={"id": str}); _table["text"] = _table.text.fillna("")
    with np.load(FINAL_LOGITS, allow_pickle=False) as _f, np.load("/kaggle/temp/prompt_groups.npz", allow_pickle=False) as _g:
        assert _f["ids"].astype(str).tolist() == _g["ids"].astype(str).tolist() == _table.id.tolist()
        _names, _lp, _group = _f["labels"].astype(str), _f["logits"].astype(np.float64), np.asarray(_g["groups"])
    _new, _seen = own_mix(_lp, _names, _table, _group, "/kaggle/temp/own"); _sub = pd.DataFrame({"id": _table.id, "model": _names[_new.argmax(1)]})
    _sub.to_parquet(OUT + ".own", index=False); validate_submission(OUT + ".own"); os.replace(OUT + ".own", OUT)
    np.savez(FINAL_LOGITS, ids=_table.id.to_numpy(dtype="U"), labels=_names, logits=_new)
    base_predictions = _sub.copy(); _base_ids = _sub.model.to_numpy(copy=True)
    print("own models mixed in:", list(_seen), flush=True)

# My own models, mixed into the blend one after the other. One that fails, takes too long or would start too late is left out.
# build_submission.py puts this stage behind the first blend of the public notebook and fills in OWN. The names in capitals that are not defined here come from there.
import glob, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

OWN = json.loads("@OWN@")
for _r in OWN["readers"]:
    _words = [_r["words"]] if "words" in _r else []  # an imitator also needs its word habits
    _hits = [[h for d in ("/kaggle/temp/inputs", "/kaggle/input") for h in sorted(glob.glob(f"{d}/**/{_r['from']}/**/{w}", recursive=True))] for w in _r["weights"] + _words]; assert all(_hits), f"weights not attached: {_r}"
    _r["weights"], _r["kind"], _r["how"] = [h[0] for h in _hits[:len(_r["weights"])]], "alone" if _words else "group", (["--words", _hits[-1][0]] if _words else ["--kinds", "group"]) + [x for k in ("split", "tokens") if k in _r for x in ("--" + k, str(_r[k]))]  # split: cards that share a big model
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
            if os.path.exists("quick_read.py"): import quick_read; quick_read.ahead(r["base"])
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


def own_rule(lp, pairs, p):
    """The answers to one prompt all come from different authors. pairs, p: two passages share a prompt with this probability."""
    sys.path.insert(0, "own")
    try:
        from pairs import distinct
    finally:
        sys.path.remove("own")
    new = distinct(lp, pairs, p); assert np.isfinite(new).all() and new.shape == lp.shape
    print(f"different authors for one prompt: {len(pairs)} likely pairs, {int((new.argmax(1) != lp.argmax(1)).sum())} / {len(new)} decisions change", flush=True)
    return new


def group_pairs(group, sure):
    """All pairs inside the groups, each with the same probability."""
    group = np.asarray(group); i, j = np.nonzero(np.triu(group[:, None] == group[None], 1)); return np.stack([i, j], 1), np.full(len(i), sure)


if FAST_COMMIT:  # the same steps on training passages, on top of a blend that knows nothing
    _t = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}); _t = _t[_t.prompt_id.isin(sorted(_t.prompt_id.unique())[:12])].groupby("prompt_id").head(3).reset_index(drop=True)
    _new, _seen = own_mix(np.zeros((len(_t), 18)), VALID_LABELS, _t, np.unique(_t.prompt_id, return_inverse=True)[1], "/kaggle/temp/own-check", strict=True)
    for _name, _answers in {**_seen, "all of them mixed": np.array(VALID_LABELS)[_new.argmax(1)]}.items():
        _right = float(np.mean(_answers == _t.model.to_numpy())); print(f"own model check: {_name} right on {_right:.3f} of {len(_t)} training passages", flush=True); assert _right > 0.35
    if OWN["groups"]:  # the same program as in the scored run, on 400 training passages with known prompts. If it fails there, the public groups are used, so it does not end this run either
        try:
            from qwen_groups import stage
            _u = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}).sample(frac=1, random_state=0).groupby("prompt_id").head(3).head(400).reset_index(drop=True); os.makedirs("/kaggle/temp/own-groups", exist_ok=True); _u[["id", "text"]].to_csv("/kaggle/temp/own-groups/query.csv", index=False)
            _cmd = own_groups_command("/kaggle/temp/own-groups/query.csv", stage(MOUNTS["qwen-3-embedding/8b"], Path(MOUNTS["ntl-olmo2-native24-final-inference-assets"]) / "ntl-native-q8-multidepth-fivefold-0679", "/kaggle/temp/own-groups"), "/kaggle/temp/own-groups/groups.npz")
            subprocess.run(_cmd, check=True, timeout=1500, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")); _z = np.load("/kaggle/temp/own-groups/groups.npz"); assert _z["ids"].tolist() == _u.id.tolist()
            _g, _k = _z["groups"], np.unique(_u.prompt_id, return_inverse=True)[1]; _a, _b = np.triu(_g[:, None] == _g[None], 1), np.triu(_k[:, None] == _k[None], 1); _found, _good = float((_a & _b).sum() / _b.sum()), float((_a & _b).sum() / max(1, _a.sum()))
            print(f"own prompt groups check: {_found:.3f} of the true pairs found, {_good:.3f} of the joined pairs right, {float(_z['seconds']):.0f} s", flush=True); assert _found > 0.75 and _good > 0.75
            own_rule(np.log(np.full((len(_u), 18), 1 / 18)), _z["pairs"][_z["p"] > 0.05], _z["p"][_z["p"] > 0.05])
        except Exception as _e:
            print("OWN PROMPT GROUPS CHECK FAILED", repr(_e)[:600], flush=True)
else:
    _table = pd.read_csv(os.path.join(DATA, "test.csv"), dtype={"id": str}); _table["text"] = _table.text.fillna("")
    with np.load(FINAL_LOGITS, allow_pickle=False) as _f, np.load("/kaggle/temp/prompt_groups.npz", allow_pickle=False) as _g:
        assert _f["ids"].astype(str).tolist() == _g["ids"].astype(str).tolist() == _table.id.tolist()
        _names, _lp, _group = _f["labels"].astype(str), _f["logits"].astype(np.float64), np.asarray(_g["groups"])
    _new, _seen = own_mix(_lp, _names, _table, _group, "/kaggle/temp/own")
    try:  # probabilities of my pair model where there are any, otherwise the public groups, which are right for about four of five pairs
        if not OWN.get("rule", True): raise RuntimeError("switched off, the later stages of the public pipeline have such a rule themselves")
        if os.path.exists("/kaggle/temp/own_groups.npz"):
            with np.load("/kaggle/temp/own_groups.npz") as _z: _on = _z["p"] > 0.05; _rule = _z["pairs"][_on], np.minimum(_z["p"][_on], 0.97)
        else: _rule = group_pairs(_group, 0.75)
        _new = own_rule(_new, *_rule)
    except Exception as _e:
        print("RULE OF DIFFERENT AUTHORS SKIPPED", repr(_e), flush=True)
    _sub = pd.DataFrame({"id": _table.id, "model": _names[_new.argmax(1)]})
    _sub.to_parquet(OUT + ".own", index=False); validate_submission(OUT + ".own"); os.replace(OUT + ".own", OUT)
    np.savez(FINAL_LOGITS, ids=_table.id.to_numpy(dtype="U"), labels=_names, logits=_new)
    base_predictions = _sub.copy(); _base_ids = _sub.model.to_numpy(copy=True)
    _own_missing = len(OWN["readers"]) - len(_seen); print("own models mixed in:", list(_seen), flush=True)

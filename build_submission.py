"""Builds my submission notebook: a strong public pipeline with my own readers and imitators mixed in.

    python build_submission.py submissions/s01-public.json

The public notebook is not part of this repository. Download it first, for example:
    kaggle kernels pull posuto/ntllm-0781-five-bicl-maxk6-pair-merged -p research/nb/ntllm-0781-five-bicl-maxk6-pair-merged -m
Its credits stay in the notebook. Every change is checked: if the public notebook is not as expected, nothing is built.
"""
import glob, hashlib, json, os, sys

CODE = ("validate.py", "groups.py", "grouping.py", "stack.py", "reader.py", "gpu.py", "imitator.py", "packed.py", "predict.py", "../pipeline/pacing.py", "../pipeline/resumable.py")

stamp = lambda s: hashlib.sha256(" ".join(s.split()).encode()).hexdigest()[:12]
FILES = '''# My own code comes from my public notebook ntl-code, because a notebook may not be larger than 1 MB. The stamps make sure that it is the expected version.
import glob, hashlib, os, shutil
_found = sorted(glob.glob("/kaggle/input/**/ntl-code/**/predict.py", recursive=True)); assert _found, "prayag1771/ntl-code is not attached"
shutil.copytree(os.path.dirname(_found[0]), "own", dirs_exist_ok=True)
for _name, _stamp in %r.items():
    assert hashlib.sha256(" ".join(open("own/" + _name, encoding="utf-8").read().split()).encode()).hexdigest()[:12] == _stamp, f"another version of {_name}"
'''

MIX = '''
def own_mix(P):
    """Mix in my own models, one after the other. One that fails, or would start too late, is left out."""
    import subprocess
    spec = json.loads(a.own) if a.own else {}
    if not spec.get("readers"):
        return P
    work, own = "/kaggle/temp/own", os.path.join(os.path.dirname(os.path.abspath(__file__)), "own"); os.makedirs(work, exist_ok=True)
    q, g = f"{work}/query.csv", f"{work}/groups.npy"; np.save(g, np.asarray(Gte)); sys.path.insert(0, own)
    from stack import mixed
    sys.path.remove(own); pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(q, index=False)
    for s in spec["readers"]:
        hours, out = (time.time() - float(os.environ.get("NTL_NB_T0", T0))) / 3600, f"{work}/{s['name']}.npz"
        try:
            if hours > spec["latest_start_h"]:
                raise RuntimeError(f"{hours:.2f} h used already")
            gc.collect(); torch.cuda.empty_cache()
            subprocess.run([sys.executable, "-u", os.path.join(own, "predict.py"), "--query", q, "--groups", g, "--base", s["base"], "--weights", *s["weights"], *s["how"], "--out", out],
                           check=True, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
            z = np.load(out, allow_pickle=False)
            assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist() and z["labels"].astype(str).tolist() == LABELS, "rows or classes differ"
            lp = z[s["kind"]].astype(np.float64); assert np.isfinite(lp).all() and lp.shape == P.shape
            Q = rowsoftmax(mixed(np.log(np.maximum(P, 1e-15)), lp, s["share"], s["inside"])); assert np.isfinite(Q).all()
            log(f"own model {s['name']}: {float(z['seconds']):.0f} s, same answer as the blend on {np.mean(lp.argmax(1) == P.argmax(1)):.3f} of the rows; share {s['share']} and weight {s['inside']} inside companies change", int((Q.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions")
            P = Q
        except Exception as e:  # keep the checked blend rather than lose the submission
            log("OWN MODEL SKIPPED", s["name"], repr(e))
    return P


'''

CHECK = '''# Commit-run check of my own models: weights, forward pass and groups, on training passages.
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd
OWN = json.loads(%r)
for _r in OWN["readers"]:
    _words = [_r["words"]] if "words" in _r else []; _hits = [sorted(glob.glob(f"/kaggle/input/**/{_r['from']}/**/{w}", recursive=True)) for w in _r["weights"] + _words]; assert all(_hits), f"weights not attached: {_r}"
    _r["weights"], _r["kind"], _r["how"] = [h[0] for h in _hits[:len(_r["weights"])]], "alone" if _words else "group", ["--words", _hits[-1][0]] if _words else ["--kinds", "group"]
    _r["base"] = str(MOUNTS[_r["base"]]) if _r["base"] in MOUNTS else sorted(glob.glob(f"/kaggle/input/**/{_r['base']}", recursive=True))[0]; print("own model", _r["name"], _r["weights"], _r["base"])
if FAST_COMMIT and OWN["readers"]:
    os.makedirs("/kaggle/temp/own-check", exist_ok=True); _t = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}); _t = _t[_t.prompt_id.isin(sorted(_t.prompt_id.unique())[:12])].groupby("prompt_id").head(3)
    _t[["id", "text"]].to_csv("/kaggle/temp/own-check/q.csv", index=False); np.save("/kaggle/temp/own-check/g.npy", np.unique(_t.prompt_id, return_inverse=True)[1])
    for _r in OWN["readers"]:
        subprocess.run([sys.executable, "-u", "own/predict.py", "--query", "/kaggle/temp/own-check/q.csv", "--groups", "/kaggle/temp/own-check/g.npy", "--base", _r["base"], "--weights", *_r["weights"], *_r["how"], "--out", "/kaggle/temp/own-check/o.npz"],
                       check=True, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
        _z = np.load("/kaggle/temp/own-check/o.npz"); _a = float(np.mean(_z["labels"][_z[_r["kind"]].argmax(1)] == _t.model.to_numpy())); print(f"own model check: {_r['name']} right on {_a:.3f} of {len(_t)} training passages"); assert _a > 0.35
'''


GUARD = '''# Time guard. A run of more than 9 hours gets no score at all. The answers of the base ensemble are saved by now, and every later stage keeps them if it fails.
# So after {h} hours the programs of the later stages are ended, and the notebook finishes with what it has.
if not FAST_COMMIT:
    import threading, psutil

    def _time_guard():
        while time.monotonic() - NOTEBOOK_STARTED < {h} * 3600:
            time.sleep(5)
        print(f"TIME GUARD: {{(time.monotonic() - NOTEBOOK_STARTED) / 3600:.2f}} h used, the later stages are ended now", flush=True)
        while True:
            for child in psutil.Process().children():
                try:
                    if any(part.endswith(".py") for part in child.cmdline()):
                        for p in child.children(recursive=True) + [child]:
                            p.kill()
                except psutil.Error:
                    pass
            time.sleep(2)
    threading.Thread(target=_time_guard, daemon=True).start()
'''


def build(path):
    spec = json.load(open(path, encoding="utf-8")); src = spec["public_notebook"]; out = os.path.splitext(path)[0]
    nb = json.load(open(glob.glob(os.path.join(src, "*.ipynb"))[0], encoding="utf-8")); meta = json.load(open(os.path.join(src, "kernel-metadata.json"), encoding="utf-8"))
    cells = [{**c, "source": "".join(c["source"]), **({"outputs": [], "execution_count": None} if c["cell_type"] == "code" else {})} for c in nb["cells"]]
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    def change(old, new):
        hit = [c for c in cells if c["cell_type"] == "code" and old in c["source"]]
        assert len(hit) == 1 and hit[0]["source"].count(old) == 1, f"expected exactly once in the public notebook: {old[:80]!r}"
        hit[0]["source"] = hit[0]["source"].replace(old, new); return cells.index(hit[0])
    readers = spec.get("readers", [])
    if readers:
        own = json.dumps({"readers": readers, "latest_start_h": spec.get("latest_start_h", 6.5)})
        change('p.add_argument("--pair_bs", type=int, default=4)\n', 'p.add_argument("--pair_bs", type=int, default=4)\np.add_argument("--own", default="")\n')
        change("P = pair_mix(bicl_distinct(bicl_family(bicl_mix(blend(LP)))))\n", MIX.strip("\n") + "\n\n\nP = own_mix(pair_mix(bicl_distinct(bicl_family(bicl_mix(blend(LP))))))\n")
        run = change('        "--pair_bs",\n        "4",\n', '        "--pair_bs",\n        "4",\n        "--own",\n        json.dumps(OWN),\n')
        cells[run:run] = [code(FILES % {os.path.basename(f): stamp(open(f, encoding="utf-8").read()) for f in CODE}), code(CHECK % own)]
        if spec.get("short_check"):  # the public readers were checked in the run of the unchanged notebook; loading them all takes most of an hour
            change("# Commit-run check of the Bi-Cluster readers on the scoring image: mounts, weights, forward, heads.\nif FAST_COMMIT:\n", "# Commit-run check of the Bi-Cluster readers: done in the run of the unchanged notebook, left out here.\nif False:\n")
    if hours := spec.get("guard_h"):
        cells.insert(change('    print("Base assignments checked", len(base_predictions))\n', '    print("Base assignments checked", len(base_predictions))\n') + 1, code(GUARD.format(h=hours)))
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": spec["about"]})
    nb["cells"] = cells; os.makedirs(out, exist_ok=True); name = spec["slug"] + ".ipynb"
    for c in cells:
        c.pop("id", None)
    nb["nbformat_minor"] = min(nb.get("nbformat_minor", 4), 4)
    keep = {k: meta[k] for k in ("language", "kernel_type", "enable_gpu", "enable_internet", "dataset_sources", "competition_sources", "kernel_sources", "model_sources", "machine_shape", "docker_image") if k in meta}
    keep["kernel_sources"] = [k for k in keep["kernel_sources"] if k] + spec.get("kernels", []) + (["prayag1771/ntl-code"] if readers else []); keep["dataset_sources"] = keep["dataset_sources"] + spec.get("datasets", [])
    json.dump(nb, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"id": "prayag1771/" + spec["slug"], "title": spec["slug"], "code_file": name, "is_private": spec.get("private", True), **keep}, open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
    size = os.path.getsize(os.path.join(out, name)); assert size < 1_000_000, f"{size} bytes, but Kaggle takes at most 1 MB"
    print(f"built {out}: {len(cells)} cells, {len(readers)} own models, private: {spec.get('private', True)}")


if __name__ == "__main__":
    build(sys.argv[1])

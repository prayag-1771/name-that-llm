"""Builds my submission notebook: a strong public pipeline with my own readers and imitators mixed in.

    python build_submission.py submissions/s02-own-reader.json

The public notebook is not part of this repository. Download it first:
    kaggle kernels pull posuto/ntllm-0792-verified775-pair-five-w4eq-sol -p research/nb/ntllm-0792-verified775-pair-five-w4eq-sol -m
Its credits stay in the notebook. It works in stages and saves its answers after each one. If a run takes longer than 8 hours and 40 minutes, it goes
back to the last finished stage, because Kaggle gives no score to a run of more than 9 hours. My models are one more stage (own_stage.py). Every change
is checked: if the public notebook is not as expected, nothing is built.
"""
import ast, base64, glob, hashlib, json, lzma, os, re, sys

CODE = ("validate.py", "groups.py", "grouping.py", "stack.py", "reader.py", "gpu.py", "imitator.py", "packed.py", "predict.py", "split.py", "pairs.py", "regroup.py", "../pipeline/pacing.py", "../pipeline/resumable.py")

stamp = lambda s: hashlib.sha256(" ".join(s.split()).encode()).hexdigest()[:12]
FILES = '''# My own code comes from my public notebook ntl-code, because a notebook may not be larger than 1 MB. The stamps make sure that it is the expected version.
import glob, hashlib, os, shutil
_found = sorted(glob.glob("/kaggle/input/**/ntl-code/**/predict.py", recursive=True)); assert _found, "prayag1771/ntl-code is not attached"
shutil.copytree(os.path.dirname(_found[0]), "own", dirs_exist_ok=True)
for _name, _stamp in %r.items():
    assert hashlib.sha256(" ".join(open("own/" + _name, encoding="utf-8").read().split()).encode()).hexdigest()[:12] == _stamp, f"another version of {_name}"
'''
AFTER = "if not FAST_COMMIT and _pair_ok: _ntl_checkpoint('01_pair')\n"  # my stage follows here; the notebook goes back to the checkpoint whose name comes last
STAGE = "\nexec(compile(Path('ntl_stage_own.py').read_text(encoding='utf8'),'ntl_stage_own.py','exec'),globals())\nif not FAST_COMMIT: _ntl_checkpoint('01_with_own')\n"

COMMAND = '''
def own_groups_command(query, base, out):  # my program that finds the answers to one prompt, see regroup.py
    import glob, sys
    at = lambda p: sorted(glob.glob("/kaggle/input/**/" + p, recursive=True))[0]
    return [sys.executable, "-u", "own/regroup.py", "--query", str(query), "--base", str(base), "--adapter", at("prompt_emb_q8_soup50/**/adapter_model.safetensors"), "--pairs", at("@FROM@/**/pairs.npz"), "--out", str(out)]
'''
GROUPS = COMMAND + '''
if a.group_embed_base:
    try:  # If my groups fail, the public way below runs as before.
        import subprocess
        from qwen_groups import stage
        subprocess.run(own_groups_command(os.path.join(a.data, "test.csv"), stage(a.group_embed_base, a.group_embed_assets, a.group_work), "/kaggle/temp/own_groups.npz"), check=True, timeout=1500,
                       env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
        with np.load("/kaggle/temp/own_groups.npz") as _z:
            assert _z["ids"].tolist() == test.id.astype(str).tolist() and np.bincount(_z["groups"]).max() <= 18
            Gte = _z["groups"]
        a.group_embed_base = ""; log("my prompt groups are used:", len(np.unique(Gte)), "groups")
    except Exception as _e:
        log("MY PROMPT GROUPS SKIPPED, the public ones are used:", repr(_e)[:300])
        if os.path.exists("/kaggle/temp/own_groups.npz"): os.remove("/kaggle/temp/own_groups.npz")

if a.group_embed_base:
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

    def change_packed(name, old, new):
        """The same for a program that the public notebook stores in packed form: a cell behind it changes the unpacked file."""
        hit = [c for c in cells if c["cell_type"] == "code" and f'open("{name}", "w"' in c["source"] and "b85decode" in c["source"]]; assert len(hit) == 1, name
        text = lzma.decompress(base64.b85decode(re.search(r'b85decode\("([^"]+)"\)', hit[0]["source"]).group(1))).decode(); assert text.count(old) == 1, f"expected exactly once in {name}: {old[:80]!r}"; ast.parse(text.split("\n", 1)[1].replace(old, new))
        assert '"""' not in new; cells.insert(cells.index(hit[0]) + 1, code(f"# My change to {name}: prompt groups from my pair model, see regroup.py in ntl-code.\n_new = r\"\"\"{new}\"\"\"\n_text = open({name!r}, encoding='utf-8').read(); assert _text.count({old!r}) == 1\nopen({name!r}, 'w', encoding='utf-8').write(_text.replace({old!r}, _new))"))
    readers = spec.get("readers", [])
    if readers:
        own = json.dumps({"readers": readers, "latest_start_h": spec.get("latest_start_h", 6.5), "most_minutes": spec.get("most_minutes", 45), "groups": spec.get("groups", "")})
        text = open("own_stage.py", encoding="utf-8").read(); assert text.count('"@OWN@"') == 1
        if spec.get("groups"): change_packed("infer.py", "if a.group_embed_base:\n", GROUPS.replace("@FROM@", spec["groups"]).lstrip("\n")); text = text.replace("\n\ndef own_mix(", COMMAND.replace("@FROM@", spec["groups"]) + "\n\ndef own_mix(", 1)
        worker = change(AFTER, AFTER + STAGE)
        cells[worker:worker] = [code(FILES % {os.path.basename(f): stamp(open(f, encoding="utf-8").read()) for f in CODE}), code("%%writefile ntl_stage_own.py\n" + text.replace('"@OWN@"', repr(own)))]
        if spec.get("short_check"):  # the public readers were checked in the run of the unchanged notebook; loading them takes most of the time
            change("# Commit-run check of the Bi-Cluster readers on the scoring image: mounts, weights, forward, heads.\nif FAST_COMMIT:\n", "# Commit-run check of the Bi-Cluster readers: done in the run of the unchanged notebook, left out here.\nif False:\n")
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
    print(f"built {out}: {len(cells)} cells, {len(readers)} own models, private: {spec.get('private', True)}, {size // 1000} KB")


if __name__ == "__main__":
    build(sys.argv[1])

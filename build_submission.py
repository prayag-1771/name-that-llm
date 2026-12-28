"""Builds my submission notebook: a strong public pipeline with my own readers and imitators mixed in.

    python build_submission.py submissions/s02-own-reader.json

While a scored run still uses ntl-code, that notebook must not be run again. A second argument then names a folder with the published version of my code,
or the recipe takes my files from a Kaggle model with numbered versions ("own", stored by jobs/m04-own-files), which never disturbs a running score.

The public notebook is not part of this repository. Download it first:
    kaggle kernels pull siemmebrahtu/0-775-four-group-readers-what-helped-what-didn-t -p research/nb/0-775-four-group-readers-what-helped-what-didn-t -m
Its credits stay in the notebook. It works in stages and saves its answers after each one. If a run takes longer than 8 hours and 40 minutes, it goes
back to the last finished stage, because Kaggle gives no score to a run of more than 9 hours. My models are one more stage (own_stage.py). Every change
is checked: if the public notebook is not as expected, nothing is built.
"""
import glob, hashlib, json, os, sys

CODE = ("validate.py", "groups.py", "grouping.py", "stack.py", "reader.py", "gpu.py", "imitator.py", "packed.py", "predict.py", "split.py", "pairs.py", "regroup.py", "../pipeline/pacing.py", "../pipeline/resumable.py")

stamp = lambda s: hashlib.sha256(" ".join(s.split()).encode()).hexdigest()[:12]
FILES = '''# My own code comes from my notebook ntl-code, because a notebook may not be larger than 1 MB. The stamps make sure that it is the expected version.
import glob, hashlib, os, shutil
_found = sorted(glob.glob("/kaggle/input/**/ntl-code/**/predict.py", recursive=True)); assert _found, "prayag1771/ntl-code is not attached"
shutil.copytree(os.path.dirname(_found[0]), "own", dirs_exist_ok=True)
for _name, _stamp in %r.items():
    assert hashlib.sha256(" ".join(open("own/" + _name, encoding="utf-8").read().split()).encode()).hexdigest()[:12] == _stamp, f"another version of {_name}"
'''
AFTER = "if not FAST_COMMIT: _ntl_checkpoint('01_base')\n"  # my stage follows here; the notebook goes back to the checkpoint whose name comes last
STAGE = "\nexec(compile(Path('ntl_stage_own.py').read_text(encoding='utf8'),'ntl_stage_own.py','exec'),globals())\nif not FAST_COMMIT: _ntl_checkpoint('01_with_own')\n"

COMMAND = '''
def own_groups_command(query, base, out):  # my program that finds the answers to one prompt, see regroup.py
    import glob, sys
    at = lambda p: next(h for d in ("/kaggle/temp/inputs", "/kaggle/input") for h in sorted(glob.glob(d + "/**/" + p, recursive=True)))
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


START = '''
import shutil, subprocess
if not FAST_COMMIT:  # copies the files of the next stages to the local disk while the GPUs are busy, see near.py; ends together with this program
    try: subprocess.Popen([sys.executable, "-u", "/kaggle/working/near.py", *@PATTERNS@], stdin=subprocess.DEVNULL)
    except Exception as _e: print("no copies in advance:", repr(_e)[:200], flush=True)
else:  # short check: are the copies complete, and do the two streamed models read the same numbers from them?
    sys.path.append("/kaggle/working"); import near as _near; os.makedirs(_near.PLACE, exist_ok=True)
    _by = [_near.needed(p) for p in @PATTERNS@]; assert all(_by), "a model is missing"; _some = [min(f, key=os.path.getsize) for f in _by[-2:]]; _gb = lambda f: round(sum(map(os.path.getsize, f)) / 1e9)
    print("copies in advance:", [f"{len(f)} files, {_gb(f)} GB" for f in _by], "| first ones:", [[os.path.basename(x) for x in f[:3]] for f in _by[-2:]], "| the GPUs are", "busy" if _near.busy() else "idle", "| free on the local disk:", round(shutil.disk_usage(_near.PLACE).free / 1e9), "GB", flush=True)
    _t = time.time(); _near.MOST = 1e12; _near.main(_some, busy=lambda: True); _sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); _got = [_near.near(f) for f in _some]
    print("copies check:", _gb(_some), "GB in", round(time.time() - _t), "s; local:", [g != f for f, g in zip(_some, _got)], "same content:", [_sha(f) == _sha(g) for f, g in zip(_some, _got)], flush=True); assert all(g != f for f, g in zip(_some, _got))
    for _module, _f in (("glm_reader", _some[-2]), ("kimi_reader", _some[-1])):
        _m, _r = __import__(_module), []
        for _turn in range(2):  # first from the copy, which then disappears, and a second time from the input folder
            _s = _m.Store([os.path.dirname(_f)]); _names = [(k, None) for k, v in _s.loc.items() if str(v[0]) == _f and v[1] in (getattr(_m, "DT", None) or _m.GDT)][:40]; _r.append(_s.get_many(_names)); _s.close(); _near.drop(_f); _r.append(os.path.exists(_near.name(_f)))
        print("streamed model check:", _module, len(_names), "tables, same numbers:", all(bool((_r[0][k] == _r[2][k]).all()) for k, _ in _names), "| copy gone after use:", not _r[1], flush=True)
    shutil.rmtree(_near.PLACE, ignore_errors=True)
'''
NEAR = "sys.path.append('/kaggle/working'); from near import drop, folder, give, take"


def quick_inputs(change, cells, code):
    """Large files come from models instead of datasets, see fast_inputs.py. The check run then loads three of the large readers from there."""
    here = change("exec(compile(Path('ntl_stage_9.py').read_text(encoding='utf8'),'ntl_stage_9.py','exec'),globals())\n", """import fast_inputs
_search = Path('ntl_stage_9.py').read_text(encoding='utf8')
try:
    print(fast_inputs.prepare(), "files with a fast copy", flush=True); _search = fast_inputs.look_here_first(_search)
except Exception as _e:
    print("NO FAST COPIES, everything is read from where it was:", repr(_e)[:300], flush=True)
    if FAST_COMMIT: raise
exec(compile(_search,'ntl_stage_9.py','exec'),globals())
_slow = fast_inputs.report(MOUNTS, MOUNT_FILES)
if FAST_COMMIT: assert not _slow, "an input is still slow"
""", "stage_worker.py")
    cells.insert(here, code("%%writefile fast_inputs.py\n" + open("fast_inputs.py", encoding="utf-8").read()))
    change('"/kaggle/input/ntl-v24-assets") if os.path.isdir(p))\n', '"/kaggle/input/ntl-v24-assets") if os.path.isdir(p))\n_v24 = fast_inputs.fast(_v24)\n', "ntl_stage_10.py")
    change('for h in sorted(glob.glob(f"/kaggle/input/{p}/config.json"))]', 'for r in (fast_inputs.PLACE, "/kaggle/input") for h in sorted(glob.glob(f"{r}/{p}/config.json"))]', "ntl_stage_10.py")
    change('wheels = (glob.glob(f"/kaggle/input/datasets/lightningv08/{tail}")', 'wheels = (glob.glob(f"/kaggle/temp/inputs/datasets/lightningv08/{tail}") or glob.glob(f"/kaggle/input/datasets/lightningv08/{tail}")', "bicl_reader.py")
    change('p for p in (root / "datasets/harshitakumari256" / slug,', 'p for p in (Path("/kaggle/temp/inputs/datasets/harshitakumari256") / slug, root / "datasets/harshitakumari256" / slug,', "duel_apply.py")
    change('''        print(f"bicl smoke ok: {_spec['name']} accuracy {_acc:.3f} on {len(_tr)} train rows, {time.time() - _t:.0f} s", flush=True)\n''', '''        print(f"bicl smoke ok: {_spec['name']} accuracy {_acc:.3f} on {len(_tr)} train rows, {time.time() - _t:.0f} s", flush=True)
    # the 27B reader on the same rows, started as infer.py starts it
    _t, _out = time.time(), "/kaggle/temp/bicl-smoke/r27.npz"
    subprocess.run([sys.executable, "-u", "r27_stage.py", "--query", "/kaggle/temp/bicl-smoke/query.csv", "--out", _out, "--adapter-dir", str(MOUNTS["ntl-27b-adapters-pub"] / "e162_adapter"), "--reference", str(MOUNTS["qwen38-27b-nf4-name-that-llm"]),
                    *[x for i in range(1, 5) for x in ("--shard", str(MOUNTS[f"ntl-27b-nf4-shard{i}"] / f"model-{i:05d}-of-00004.safetensors"))], "--batch-size", "12", "--work", "/kaggle/temp/r27/base", "--wheels-assets", str(MOUNTS["ntl-olmo2-native24-final-inference-assets"])], check=True)
    _r = np.load(_out); _acc = float((_r["labels"].astype(str)[_r["logits"].argmax(1)] == _tr.model.to_numpy()).mean()); assert _r["ids"].astype(str).tolist() == _tr.id.astype(str).tolist() and _acc >= 0.5, _acc
    print(f"27B check ok: accuracy {_acc:.3f} on {len(_tr)} train rows, {time.time() - _t:.0f} s", flush=True)
    import shutil; shutil.rmtree("/kaggle/temp/r27", ignore_errors=True)
''', "ntl_stage_22.py")


def faster(change, cells, code, patterns):
    """The same results in less time on a machine with a slow input drive."""
    here = change("_ntl_checkpoint('00_cpu')\n", "_ntl_checkpoint('00_cpu')\n" + START.replace("@PATTERNS@", repr(patterns)), "stage_worker.py")
    cells.insert(here, code("%%writefile near.py\n" + open("near.py", encoding="utf-8").read()))
    for f in ("glm_reader.py", "kimi_reader.py"):
        change("                self.fds[p] = os.open(p, os.O_RDONLY)\n", f"                import sys; {NEAR}\n                self.fds[p] = take(p, self.fds)\n", f)
        change("            for fd in self.fds.values():\n                os.close(fd)\n            self.fds.clear()\n", "            self.fds.clear()  # closes them, see Open in near.py\n", f)
    change("        n = os.path.getsize(a)\n        with open(b, \"wb\") as fh:\n", f"        n = os.path.getsize(a)\n        import sys; {NEAR}\n        if give(a, b): continue\n        with open(b, \"wb\") as fh:\n", "bicl_reader.py")
    change('            model = load_model(spec["path"], log)\n', f'            import sys; {NEAR}\n            model = load_model(folder(spec["path"]), log)\n            for _f in os.listdir(spec["path"]): drop(os.path.join(spec["path"], _f))\n', "bicl_reader.py")


def kimi_in_time(change, kimi_end):
    """Kimi has no time limit of its own. If it cannot be ready in time, it stops at once, and the four quick stages after it still run."""
    change("            st.attn(i, Wd[st.dev], chunked)\n", """            if st is sts[0] and i >= 8 and os.environ.get("NTL_KIMI_END") and time.time() + (time.time() - t_start) / i * (L - i) > float(os.environ["NTL_KIMI_END"]) + 300:
                raise TimeoutError(f"Kimi would not be ready in time: layer {i} of {L} after {time.time() - t_start:.0f} s")
            st.attn(i, Wd[st.dev], chunked)
""", "kimi_reader.py")
    change('''                cmd,
                check=True,
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
''', f'''                cmd,
                check=True,
                timeout=max(1, started + {kimi_end} * 3600 + 600 - time.time()),
                env=dict(
                    os.environ,
                    NTL_KIMI_END=str(started + {kimi_end} * 3600),
                    OMP_NUM_THREADS="1",
''', "kimi_apply.py")


TELL = '''# Kaggle shows no log of a scored run. If a step of the pipeline failed, a fixed share of the answers is spoiled here, and the score tells which step
# it was, see checkup.py. If every step worked, the answers stay as they are.
import checkup
try:
    if FAST_COMMIT:  # only a test on made-up answers
        _ids = [str(i) for i in range(1800)]; _all = [VALID_LABELS[i % 18] for i in range(1800)]
        print("checkup test, answers that stay:", [round(sum(a == b for a, b in zip(_all, checkup.spoil(_ids, _all, VALID_LABELS, k))) / 1800, 3) for k in checkup.KEEP], flush=True)
    else:
        _frame = pd.read_parquet(OUT); _frame["model"] = checkup.finish(_frame.id.astype(str).tolist(), _frame.model.tolist(), VALID_LABELS, _ntl_report["stage"], "@WHICH@")
        _aside = str(OUT) + ".checkup"; _frame.to_parquet(_aside, index=False); validate_submission(_aside); os.replace(_aside, OUT)
except Exception as _e:
    print("no checkup, the answers stay:", repr(_e)[:300], flush=True)
    if FAST_COMMIT: raise
'''


def quick_reading(change, cells, code):
    """All large models that one reader alone would load are read with many readers, see quick_read.py. The answers stay the same."""
    here = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith("%%writefile stage_worker.py")); cells.insert(here, code("%%writefile quick_read.py\n" + open("quick_read.py", encoding="utf-8").read()))
    call = "import quick_read; quick_read.ahead"
    change("    nl = AutoConfig.from_pretrained(path).num_hidden_layers\n", f"    {call}(path, loaded=quick_read.on_gpus)\n    nl = AutoConfig.from_pretrained(path).num_hidden_layers\n", "bicl_reader.py")  # Phi-4 and Qwen3-14B, 29 GB each
    change("if spec.get(\"precopy\") else None\n", "if spec.get(\"precopy\") and __import__(\"quick_read\").ahead(spec[\"path\"]) != 2 else None\n", "bicl_reader.py")  # Mistral and Gemma; copied as before if the memory is too small
    change("    target.mkdir(exist_ok=True,parents=True)\n    if shutil", f"    {call}(paths)\n    target.mkdir(exist_ok=True,parents=True)\n    if shutil", "r27_stage.py")
    change("    model = AutoModel.from_pretrained(\n        staged,", f"    {call}(staged)\n    model = AutoModel.from_pretrained(\n        staged,", "qwen_groups.py")
    change("        loaded = AutoModel.from_pretrained(\n", f"        {call}(self.staged)\n        loaded = AutoModel.from_pretrained(\n", "native_q8.py")
    change("        for k, p in enumerate(segs):\n", f"        for k, p in enumerate(segs):\n            {call}(p)\n", "run_pipeline.py")  # GLM-5.3-Flash, six pieces with 117 GB
    change('        "run_pipeline.py",\n', '        "run_pipeline.py",\n        "quick_read.py",\n', "ntl_stage_35.py")
    change("        t, n = time.time(), 0\n", f"        t, n = time.time(), 0\n        {call}(base)\n", "ntl_stage_44.py")
    change("def run_both(request, base, adapter, scratch):\n", f"def run_both(request, base, adapter, scratch):\n    {call}(base)\n", "duel_apply.py")


SIGNAL = '''# Kaggle shows no log of a scored run. So the notebook waits a little at the end, and the minute in which it ends tells me which of its steps worked.
# Only my own program is described that way, and the answers stay as they are. The time since the start, modulo 49 minutes, is 7 times this number:
# 0 everything worked, 1 one reader is missing in the first blend, 2 several are, 3 Kimi-K3 did not finish, 4 Kimi-K3 did not finish and a reader is missing, 5 GLM-5.3 did not work, 6 something else.
def signal_wait(minutes, number, last=8 * 60 + 35):
    """Minutes to wait. None if the end would be too close to Kaggle's limit of 9 hours."""
    wait = (7 * number - minutes) % 49
    return wait if minutes + wait <= last else None

if not FAST_COMMIT and not _ntl_report["timeout"]:
    try: _number = int(Path("/kaggle/temp/steps.txt").read_text())
    except Exception: _number = 6
    _wait = signal_wait((time.monotonic() - NOTEBOOK_STARTED) / 60, _number); print("steps:", _number, "wait:", _wait, flush=True)
    if _wait: time.sleep(60 * _wait)
'''
STEPS = '''
def _steps():
    ok = lambda name: (globals().get(name) or {}).get("status") == "applied"
    try: missing = int(Path("/kaggle/temp/missing_readers.txt").read_text()) + globals().get("_own_missing", 0)
    except Exception: missing = 2
    if not ok("_report"): return 5
    if not ok("_authors" if "_authors" in globals() else "kimi_report"): return 4 if missing else 3  # my own check by Kimi, where there is one
    return min(missing, 2) if ok("_clm_report") and ok("atlas_report") else 6
if not FAST_COMMIT: Path("/kaggle/temp/steps.txt").write_text(str(_steps()))
'''


def signal(change, cells, code):
    """The minute in which a scored run ends tells which step did not work."""
    change("if not FAST_COMMIT: _ntl_checkpoint('08_sibling')", "if not FAST_COMMIT: _ntl_checkpoint('08_sibling')\n" + STEPS, "stage_worker.py")
    change('log("members failed:", failed if failed else "none")\n', 'log("members failed:", failed if failed else "none")\ntry: open("/kaggle/temp/missing_readers.txt", "w").write(str(sum(s["type"] == "bicl" and s["name"] not in BICL for s in specs)))\nexcept OSError: pass\n', "infer.py")
    here = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "_ntl_report=guard(" in c["source"]); cells.insert(here + 1, code(SIGNAL))


def tell(change, cells, code, which):
    """The scored run notes which steps worked and reports the first or the last failed one through its score."""
    change("    print('Checkpoint',tag,round(time.monotonic()-NOTEBOOK_STARTED,1),flush=True)\n", "    print('Checkpoint',tag,round(time.monotonic()-NOTEBOOK_STARTED,1),flush=True)\n    import checkup; checkup.note(tag, (time.monotonic()-NOTEBOOK_STARTED)/3600, globals())\n", "stage_worker.py")
    end = change("    assert _ntl_report['exit']==0 and _ntl_report['stage']=='00_cpu' and not _ntl_report['timeout']\nvalidate_submission(OUT)", "    assert _ntl_report['exit']==0 and _ntl_report['stage']=='00_cpu' and not _ntl_report['timeout']\nvalidate_submission(OUT)")
    cells.insert(end + 1, code(TELL.replace("@WHICH@", which)))
    cells.insert(next(i for i, c in enumerate(cells) if c["source"].startswith("%%writefile stage_worker.py")), code("%%writefile checkup.py\n" + open("checkup.py", encoding="utf-8").read()))


def build(path, published="."):
    spec = json.load(open(path, encoding="utf-8"))
    if "like" in spec: spec = {**json.load(open(os.path.join(os.path.dirname(path), spec["like"]), encoding="utf-8")), **spec}  # another notebook with a few changes
    src = spec["public_notebook"]; out = os.path.splitext(path)[0]
    nb = json.load(open(glob.glob(os.path.join(src, "*.ipynb"))[0], encoding="utf-8")); meta = json.load(open(os.path.join(src, "kernel-metadata.json"), encoding="utf-8"))
    cells = [{**c, "source": "".join(c["source"]), **({"outputs": [], "execution_count": None} if c["cell_type"] == "code" else {})} for c in nb["cells"]]
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

    def change(old, new, file=""):
        hit = [c for c in cells if c["cell_type"] == "code" and old in c["source"] and (not file or c["source"].startswith("%%writefile " + file))]
        assert len(hit) == 1 and hit[0]["source"].count(old) == 1, f"expected exactly once in the public notebook: {old[:80]!r}"
        hit[0]["source"] = hit[0]["source"].replace(old, new); return cells.index(hit[0])

    readers, own_model = spec.get("readers", []), spec.get("own", "")  # own: a Kaggle model with my code and weights, with the number of its version
    for start in spec.get("without_cells", []):  # pictures that are only drawn in the check run; my own stage needs their room
        gone = [c for c in cells if c["cell_type"] == "code" and c["source"].startswith(start)]; assert gone and all("VIZ" in c["source"] for c in gone), start; cells[:] = [c for c in cells if c not in gone]
    if readers:
        own = json.dumps({"readers": readers, "latest_start_h": spec.get("latest_start_h", 6.5), "most_minutes": spec.get("most_minutes", 45), "groups": spec.get("groups", ""), "rule": spec.get("rule", True)})
        text = open("own_stage.py", encoding="utf-8").read(); assert text.count('"@OWN@"') == 1
        if spec.get("groups"): change("if a.group_embed_base:\n", GROUPS.replace("@FROM@", spec["groups"]).lstrip("\n")); text = text.replace("\n\ndef own_mix(", COMMAND.replace("@FROM@", spec["groups"]) + "\n\ndef own_mix(", 1)
        worker = change(AFTER, AFTER + STAGE)
        cells[worker:worker] = [code((FILES.replace("my notebook ntl-code", "a Kaggle model of mine").replace("ntl-code/**", own_model.split("/", 1)[1].lower() + "/code").replace("ntl-code", own_model.split("/", 1)[1]) if own_model else FILES) % {os.path.basename(f): stamp(open(f if published == "." else os.path.join(published, os.path.basename(f)), encoding="utf-8").read()) for f in CODE}), code("%%writefile ntl_stage_own.py\n" + text.replace('"@OWN@"', repr(own)))]
    if spec.get("short_check"):  # the public readers were checked in the run of the unchanged notebook; loading them takes most of the time
        change("# Commit-run check of the Bi-Cluster readers on the scoring image: mounts, weights, forward, heads.\nif FAST_COMMIT:\n", "# Commit-run check of the Bi-Cluster readers: done in the run of the unchanged notebook, left out here.\nif False:\n")
    for old, new in spec.get("reader_weights", {}).items(): change(old, new, "ntl_stage_10.py")
    if spec.get("fast_inputs"): quick_inputs(change, cells, code)
    if spec.get("near"): faster(change, cells, code, spec["near"])
    if spec.get("kimi_end_h"): kimi_in_time(change, spec["kimi_end_h"])
    if spec.get("quick_reading"): quick_reading(change, cells, code)
    if spec.get("signal"): signal(change, cells, code)
    if spec.get("checkup"): tell(change, cells, code, spec["checkup"])
    if spec.get("checked_in"):  # the check run ends as soon as all inputs are found
        found = "exec(compile(Path('ntl_stage_10.py').read_text(encoding='utf8'),'ntl_stage_10.py','exec'),globals())\n"; note = f"All inputs are there. The other steps were checked in the run of {spec['checked_in']}."
        test = "import quick_read; assert quick_read.ahead([MOUNTS['llama-3-1-8b-base/default'] / 'model-00004-of-00004.safetensors']) == 2, 'quick reading does not work'; " if spec.get("quick_reading") else ""  # a file of 1.2 GB
        change(found, found + f"if FAST_COMMIT: {test}print({note!r}, flush=True); sys.exit(0)\n", "stage_worker.py")
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": spec["about"]})
    nb["cells"] = cells; os.makedirs(out, exist_ok=True); name = spec["slug"] + ".ipynb"
    for c in cells:
        c.pop("id", None)
    nb["nbformat_minor"] = min(nb.get("nbformat_minor", 4), 4)
    keep = {k: meta[k] for k in ("language", "kernel_type", "enable_gpu", "enable_internet", "dataset_sources", "competition_sources", "kernel_sources", "model_sources", "machine_shape", "docker_image") if k in meta}
    keep["kernel_sources"] = [k for k in keep["kernel_sources"] if k] + spec.get("kernels", []) + (["prayag1771/ntl-code"] if readers and not own_model else []); keep["dataset_sources"] = keep["dataset_sources"] + spec.get("datasets", []); keep["model_sources"] = keep["model_sources"] + spec.get("models", []) + ([own_model] if own_model else [])
    drop = spec.get("drop", []); assert set(drop) <= set(keep["dataset_sources"]), "not attached anyway"; keep["dataset_sources"] = [d for d in keep["dataset_sources"] if d not in drop]
    inputs = sum(len(v) for k, v in keep.items() if k.endswith("_sources")); assert inputs <= 50, f"{inputs} inputs, but Kaggle takes at most 50"
    json.dump(nb, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    json.dump({"id": "prayag1771/" + spec["slug"], "title": spec["slug"], "code_file": name, "is_private": spec.get("private", True), **keep}, open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
    size = os.path.getsize(os.path.join(out, name)); assert size < 1_000_000, f"{size} bytes, but Kaggle takes at most 1 MB"
    print(f"built {out}: {len(cells)} cells, {len(readers)} own models, {inputs} inputs, private: {spec.get('private', True)}, {size // 1000} KB")


if __name__ == "__main__":
    build(*sys.argv[1:3])

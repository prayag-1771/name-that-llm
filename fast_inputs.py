"""Reads the input files of a submission from the place where they arrive fastest.

How fast Kaggle's machines read an attached file depends on the day and on how it is attached. On 28 December 2026 files attached as models came at 70 to
1000 MB per second on all machines that I measured, but files attached as datasets or as outputs of other notebooks at only 0.5 to 4. One day
earlier a dataset still came at 236 MB per second. On a slow day a 24B reader (13 GB) needs an hour only to be read, and the GLM-5.3-Flash pieces (118 GB)
would need more time than a run may take. So everything large comes from models:

    PACKS   my own model with exact copies of the files. Large files lie next to each other, their name is the full path without any /. Small ones are in the
            folder small. index.json names the size, the sha256 and the stored name of each file (Kaggle took the ~ out of the names).
    TWINS   public models with the same files as a dataset (compared by size, md5 and crc32c).

prepare() builds the folder PLACE, which looks like /kaggle/input and only consists of links. If a copy is missing or has another size, the
original is read, only slower. A notebook may have at most 50 inputs, so the originals of a few large files are no longer attached ("drop" in the
settings of the notebook). For those my own model is the only source.
"""
import json, os, sys

ROOT, PLACE = os.environ.get("NTL_ROOT", "/kaggle/input"), os.environ.get("NTL_PLACE", "/kaggle/temp/inputs")
PACKS = [f"models/prayag1771/ntl-inputs/other/{v}/1" for v in ("parts", "base27", "mistral")]
GLM = "models/minhtu123/glm-5-3-iq3xxs-layer-segments/gguf/"
TWINS = {"datasets/jinghengwu/ntl-flash-iq3xxs-segs": GLM + "flash/1", "datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a": GLM + "glm53-a/1", "datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b": GLM + "glm53-b/1"}


def link(to, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.lexists(path): os.remove(path)
    os.symlink(to, path)


def prepare(say=print):
    """Builds PLACE. Returns the number of files in it. What is missing or damaged is left out."""
    count = 0
    for pack in PACKS:
        try:
            here = os.path.join(ROOT, pack)
            for path, (size, _, own) in json.load(open(os.path.join(here, "index.json"))).items():
                mine = os.path.join(here, own.replace("~", "") if own else "small/" + path)
                if os.path.isfile(mine) and os.path.getsize(mine) == size: link(mine, os.path.join(PLACE, path)); count += 1
        except Exception as x: say("fast copies not used:", pack, repr(x)[:200])
    for old, new in TWINS.items():
        try:
            for f in os.listdir(os.path.join(ROOT, new)):
                if f.endswith(".gguf"): link(os.path.join(ROOT, new, f), os.path.join(PLACE, old, f)); count += 1
        except Exception as x: say("fast copies not used:", new, repr(x)[:200])
    return count


def fast(path):
    """The fast copy of a file or folder below ROOT if there is one, otherwise the path itself."""
    other = os.path.join(PLACE, os.path.relpath(os.fspath(path), ROOT)); return other if os.path.exists(other) else os.fspath(path)


def look_here_first(source):
    """The public notebook looks for each input in two folders and compares the size of every file (its stage 9). This puts PLACE in front of them."""
    old = "choices=[root/rel,"; assert source.count(old) == 1, "the public notebook looks for its inputs in another way now"
    return source.replace(old, f"choices=[Path({PLACE!r})/rel, root/rel,")


def report(mounts, files, say=print):
    """mounts: name -> folder, files: name -> [path, {file: size}] as in the public notebook. Returns the names that are still read from a dataset or an output."""
    slow = [k for k, v in files.items() if not v[0].startswith("models/") and not str(mounts[k]).startswith(PLACE)]
    say("inputs with a fast copy:", sum(str(m).startswith(PLACE) for m in mounts.values()), "| still read from datasets:", slow or "none"); return slow


def check(threads=8, say=print):
    """Compares every file of the packs with the sha256 in its index."""
    import hashlib, time
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        path, size, sha = job; h, n = hashlib.sha256(), 0
        with open(os.path.join(PLACE, path), "rb") as f:
            while b := f.read(8 << 20): h.update(b); n += len(b)
        return n == size and h.hexdigest() == sha
    t = time.time(); jobs = [(p, v[0], v[1]) for pack in PACKS for p, v in json.load(open(os.path.join(ROOT, pack, "index.json"))).items()]
    with ThreadPoolExecutor(threads) as pool: good = list(pool.map(one, sorted(jobs, key=lambda j: -j[1])))
    total = sum(j[1] for j in jobs) / 1e9; say(f"{sum(good)} of {len(jobs)} files are exact copies, {total:.1f} GB in {time.time() - t:.0f} s ({1000 * total / (time.time() - t):.0f} MB/s)"); return all(good)


if __name__ == "__main__":
    print(prepare(), "files", flush=True); sys.exit(0 if check() else 1)

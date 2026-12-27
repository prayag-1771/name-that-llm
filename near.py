"""Copies huge model files from Kaggle's input folder to the local disk while the GPUs are busy with something else.

The input folder is a network drive. On a slow machine it gives 20 to 70 MB per second, and a scored run of the public pipeline reads several
hundred GB: it then spends hours waiting and is stopped before its last stages. But while a reader computes, nobody uses the drive. This program
uses that time. It copies the files in the order in which they are needed, and it pauses whenever the GPUs are idle, because then a
stage is waiting for the drive itself. Only a small stock lies on the local disk at any time: a used copy makes room for the next file.

    python near.py PATTERN [PATTERN ...]        in the order in which the files are needed

A stage asks near(path) and gets the local copy if it is complete, otherwise the path it asked for. Nothing depends on the copies.
"""
import glob, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

PLACE, BLOCK, READERS, SPARE = os.environ.get("NTL_NEAR", "/kaggle/temp/near"), 16 << 20, 6, 80e9  # SPARE: bytes that always stay free on the local disk
MOST = float(os.environ.get("NTL_NEAR_MOST", 40e9))  # bytes that may lie on the local disk at the same time: Kaggle ends a run without a message at about 100 GB
name = lambda path: os.path.join(PLACE, os.path.realpath(path).strip("/").replace("/", "~").replace("\\", "~").replace(":", ""))


def near(path):
    """The local copy of a file, or the file itself. A file that a stage already reads from the network drive is not copied any more."""
    try:
        path = os.fspath(path); mine = name(path)
        if os.path.exists(mine) and os.path.getsize(mine) == os.path.getsize(path): return mine
        if os.path.isdir(PLACE): open(mine + ".used", "w").close()
    except Exception: pass
    return path


def drop(path):
    """The stage has finished with this file: its copy goes away, never the original."""
    try: mine = name(path); open(mine + ".used", "w").close(); os.remove(mine)
    except OSError: pass


class Open(int):
    """The number of an open file. The file is closed when nobody holds this number any more, so never in the middle of a read."""
    def __del__(self, close=os.close): close(self)


def take(path, fds, keep=3):
    """Opens a file for a stage that reads one file after the other. fds: its open files, never closed by hand. All but the last few are given up, and their copies make room."""
    if not fds:  # a new stage begins: copies for skipped stages are of no use any more
        model = os.path.basename(name(os.sep.join(os.path.realpath(path).split(os.sep)[:6])))
        for f in os.listdir(PLACE) if os.path.isdir(PLACE) else ():
            if not f.startswith(model) and not f.endswith((".used", ".part")) and os.path.isfile(os.path.join(PLACE, f)): os.remove(os.path.join(PLACE, f))
    for p in list(fds)[:max(0, len(fds) + 1 - keep)]: fds.pop(p); drop(p)
    return Open(os.open(near(path), os.O_RDONLY | getattr(os, "O_BINARY", 0)))


def give(path, to):
    """Hands a finished copy over under a new name, without copying it once more. Returns False if there is none."""
    try:
        mine = near(path)
        if mine == os.fspath(path): return False
        if os.path.exists(to): os.remove(to)
        os.rename(mine, to); open(mine + ".used", "w").close(); return True
    except OSError: return False


def folder(path):
    """A folder that looks like the given one, but its files are the local copies where there are any."""
    try:
        path = os.fspath(path); out = name(path) + "~folder"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        for f in os.listdir(path): os.symlink(near(os.path.join(path, f)), os.path.join(out, f))
        return out
    except Exception: return path


def busy(least=40):
    """Is at least one GPU computing?"""
    r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20); return max(int(v) for v in r.stdout.split()) >= least


def needed(pattern):
    """The large files behind a pattern, in the order of the numbers in their names: layer 2 comes before layer 10."""
    return sorted((f for f in glob.glob(pattern, recursive=True) if os.path.getsize(f) > 100e6), key=lambda f: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", os.path.basename(f))])


def held():
    """Bytes in all copies, finished or not. A stage may remove one of them at any moment."""
    total = 0
    for f in os.listdir(PLACE):
        try: total += os.path.getsize(os.path.join(PLACE, f)) if not os.path.isdir(os.path.join(PLACE, f)) else 0
        except OSError: pass
    return total


def copy(path, go):
    """Copies one file in blocks and gives it its final name when it is complete. Returns False if a stage has started to read it itself."""
    mine, size = name(path), os.path.getsize(path); part = mine + ".part"; a = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)); b = os.open(part, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)); lock = threading.Lock()

    def block(o):
        while not go.wait(5): pass
        if os.path.exists(mine + ".used"): return False
        end = min(o + BLOCK, size)
        while o < end:
            if hasattr(os, "pread"): d = os.pread(a, end - o, o); n = os.pwrite(b, d, o) if d else 0
            else:  # Windows, only for tests
                with lock: os.lseek(a, o, 0); d = os.read(a, end - o); os.lseek(b, o, 0); n = os.write(b, d)
            if not n: raise OSError(f"short read of {path} at {o}")
            o += n
        return True
    try:
        with ThreadPoolExecutor(READERS) as pool: whole = all(pool.map(block, range(0, size, BLOCK)))
        ok = whole and os.path.getsize(part) == size
    finally: os.close(a); os.close(b)
    if ok: os.replace(part, mine)
    else: os.remove(part)
    return ok


def main(paths, busy=busy, every=3):
    os.makedirs(PLACE, exist_ok=True); go, end, t0, total = threading.Event(), threading.Event(), time.time(), 0; say = lambda *a: print(f"[copies {time.time() - t0:6.0f}s]", *a, flush=True)

    def watch():
        while not end.is_set():
            try: (go.set if busy() else go.clear)()
            except Exception as x: say("cannot see the GPUs:", repr(x)[:100]); go.clear()
            end.wait(every)
    threading.Thread(target=watch, daemon=True).start(); shown = t0
    try:
        for k, p in enumerate(paths):
            if os.path.exists(name(p) + ".used") or os.path.exists(name(p)): continue
            if shutil.disk_usage(PLACE).free < os.path.getsize(p) + SPARE: say("the local disk is nearly full, no more copies"); break
            while held() + os.path.getsize(p) > MOST:  # wait until a stage has used some of the copies
                time.sleep(every)
                if time.time() - t0 > 9 * 3600: return
            if os.path.exists(name(p) + ".used"): continue
            if copy(p, go): total += os.path.getsize(p)
            if time.time() - shown > 600: shown = time.time(); say(f"{total / 1e9:.0f} GB copied, file {k + 1} of {len(paths)}")
    except Exception as x: say("stopped:", repr(x)[:200])
    end.set(); say(f"finished, {total / 1e9:.0f} GB copied")


if __name__ == "__main__":
    getattr(os, "nice", lambda n: 0)(10); main([f for p in sys.argv[1:] for f in needed(p)])

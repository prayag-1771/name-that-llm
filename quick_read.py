"""Loads large models quickly from Kaggle's input drive.

The drive gives one reader 0.07 to 0.16 GB per second and 32 readers together about 1. The usual loading functions read with one, so a 29 GB model takes three to seven
minutes, and on a slow machine more than an hour. ahead() reads the files of a model with many readers before the loading function gets to them: what lies in the memory
of the machine already does not come from the drive again. Nothing is copied and nothing changes for the loading function. If this fails, loading is only slower.
"""
import json, os, threading, time

ENDINGS, NOTE = (".safetensors", ".npy", ".gguf"), "/kaggle/temp/quick_read.json"


def files_of(place):
    """The model files of a folder in the order of their names, or the given files."""
    if isinstance(place, (list, tuple)): return [os.path.realpath(f) for f in place]
    if os.path.isfile(place): return [os.path.realpath(place)]
    return [os.path.realpath(os.path.join(place, f)) for f in sorted(os.listdir(place)) if f.endswith(ENDINGS)]


def free_memory():
    with open("/proc/meminfo") as f: return next(int(l.split()[1]) * 1024 for l in f if l.startswith("MemAvailable"))


def forget(files):
    """Files of earlier models leave the memory. Otherwise the system keeps them, because they were used, and throws out the new ones instead."""
    try: old = json.load(open(NOTE))
    except (OSError, ValueError): old = []
    for f in set(old) - set(files):
        try: d = os.open(f, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)
        except OSError: pass
    os.makedirs(os.path.dirname(NOTE), exist_ok=True); json.dump(files, open(NOTE, "w"))


def on_gpus():
    """Bytes of the model that have arrived on the GPUs."""
    import torch
    return sum(torch.cuda.memory_allocated(d) for d in range(torch.cuda.device_count()))


def ahead(place, readers=32, block=8 << 20, window=10 << 30, loaded=None):
    """Returns 2 when all files are in memory. If they are too large for that, 1 as soon as the first 10 GB are there; then it stays 10 GB ahead of the loading function,
    whose progress loaded() tells in bytes. Without loaded() it reads the first files, as much as fits. Returns 0 if reading ahead is not possible."""
    try:
        files = files_of(place); forget(files); sizes = [os.path.getsize(f) for f in files]; total, free, start = sum(sizes), free_memory(), time.time(); fits = 1.02 * total + (3 << 30) < free; follow = not fits and loaded is not None
        limit = total if fits or follow else free - (5 << 30)  # without loaded() only as much as the memory can hold
        if limit <= 0 or follow and free < 1.3 * window: print(f"read ahead: not used, {total / 1e9:.1f} GB to read, {free / 1e9:.1f} GB of memory free", flush=True); return 0
        blocks = iter([(f, a, min(block, n - a)) for f, n in zip(files, sizes) for a in range(0, n, block)]); lock, enough = threading.Lock(), threading.Event(); first = min(window, total) - block if follow else limit
        now = {"given": 0, "read": 0, "active": readers, "wrong": None, "loaded": 0}

        def look():
            """Follows the loading function. The smaller one of two looks counts, because the GPUs are filled for a moment before loading."""
            zero = last = loaded()
            while now["active"]: time.sleep(.3); new = loaded(); now["loaded"] = min(new, last) - zero; last = new

        def job():
            with lock: j = next(blocks, None); now["given"] += j[2] if j else 0; place = now["given"]
            while j and follow and place > window + now["loaded"] and now["wrong"] is None: time.sleep(.1)
            return j if fits or follow or place <= limit else None

        def work():
            room, name, f = memoryview(bytearray(block)), None, None
            try:
                while now["wrong"] is None and (j := job()):
                    if j[0] != name:
                        if f: f.close()
                        name, f = j[0], open(j[0], "rb", buffering=0)
                    f.seek(j[1]); got, n = 0, 1
                    while got < j[2] and n: n = f.readinto(room[got:j[2]]); got += n
                    with lock: now["read"] += got
                    if now["read"] >= first: enough.set()
            except Exception as x: now["wrong"] = repr(x)[:120]; enough.set()
            if f: f.close()
            with lock: now["active"] -= 1; last = not now["active"]
            if last: enough.set(); s = max(time.time() - start, 1e-3); print(f"read ahead: {now['read'] / 1e9:.1f} of {total / 1e9:.1f} GB in {s:.0f} s, {now['read'] / 1e9 / s:.2f} GB/s {now['wrong'] or ''}", flush=True)
        for w in [work] * readers + [look] * follow: threading.Thread(target=w, daemon=True).start()
        enough.wait(900); return 0 if now["wrong"] else 2 if fits else 1
    except Exception as x: print("read ahead: not possible,", repr(x)[:150], flush=True); return 0

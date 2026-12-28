"""Which steps of my scored notebook really worked?

Kaggle shows no log of a scored run, only its score. Many steps of the pipeline are allowed to fail: the notebook then keeps its earlier answers and
goes on. Nobody notices, except that the score is a little lower. This program notes after every step what worked. If everything did, the answers stay
as they are. If something failed, a fixed share of the answers is spoiled on purpose, and the score tells which step it was. The message is only
about my own program, never about the test passages.

    python checkup.py            the shares, the scores they lead to, and a test on made-up answers
    python checkup.py 0.412      what a score means
"""
import hashlib, json, os, sys

FACTS = "/kaggle/temp/facts.json"
READERS = ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma")
STEPS = ("everything worked", "my groups, reader or imitator", "reader Phi-4", "reader Qwen3-14B", "reader Mistral", "reader Gemma", "GLM", "Kimi", "GPT reader or ATLAS", "last two steps")
# Share of the answers that stay when step number n is reported. The gaps are wider in the middle, because chance moves the score most there.
KEEP = (1.0, 0.0, 0.05, 0.12, 0.21, 0.32, 0.45, 0.59, 0.73, 0.87)
LAST = "08_sibling"


def note(tag, hours, names):
    """Called after every step with the variables of the pipeline. Never disturbs it."""
    try:
        facts = json.load(open(FACTS)) if os.path.exists(FACTS) else {"hours": {}}
        facts["hours"][tag] = round(hours, 3); applied = lambda n: (names.get(n) or {}).get("status") == "applied"
        if tag == "01_base": facts["groups"] = os.path.exists("/kaggle/temp/own_groups.npz"); facts["readers"] = [r for r in READERS if os.path.exists(f"/kaggle/temp/bicl/{r}.npz")]
        if tag == "01_with_own": facts["own"] = len(names.get("_seen") or {})
        if tag == "03_prefix": facts["glm"] = applied("_report")
        if tag == "04_kimi": facts["kimi"] = applied("kimi_report")
        if tag == "05_gpt": facts["gpt"] = applied("_clm_report")
        if tag == "06_atlas": facts["atlas"] = applied("atlas_report")
        os.makedirs(os.path.dirname(FACTS), exist_ok=True)
        with open(FACTS + ".new", "w") as f: json.dump(facts, f)
        os.replace(FACTS + ".new", FACTS); print("checkup", facts, flush=True)
    except Exception as e:
        print("checkup: no note", repr(e)[:200], flush=True)


def failed(facts, stage):
    """The numbers of all steps that did not work. stage: the last finished one, whose answers are handed in."""
    ok = [facts.get("groups") and facts.get("own") == 2] + [r in facts.get("readers", ()) for r in READERS] + [facts.get("glm"), facts.get("kimi"), facts.get("gpt") and facts.get("atlas"), stage == LAST]
    return [n for n, good in enumerate(ok, 1) if not good]


def spoil(ids, answers, labels, keep):
    """Keeps this share of the answers of every author and gives the others to a model of another company."""
    company = lambda m: m.split("-")[0]; order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(str(ids[i]).encode()).digest()); new = list(answers)
    for m in sorted(set(answers)):
        rows = [i for i in order if answers[i] == m]; others = [o for o in labels if company(o) != company(m)]
        for k, i in enumerate(rows[round(keep * len(rows)):]): new[i] = others[k % len(others)]
    return new


def finish(ids, answers, labels, stage, which):
    """which: 'first' or 'last' failed step. Both together tell whether one step failed or everything after it was lost, too."""
    steps = failed(json.load(open(FACTS)) if os.path.exists(FACTS) else {}, stage) or [0]; n = steps[0 if which == "first" else -1]
    print("checkup: failed steps", [STEPS[s] for s in steps if s], "| reported:", STEPS[n], flush=True)
    return list(answers) if n == 0 else spoil(ids, answers, labels, KEEP[n])


def meaning(score, full=(0.735, 0.785), share=1300):
    """The steps that fit a score, best first. full: the score that the unspoiled answers may have. share: test passages behind the public score."""
    fits = []
    for n, k in enumerate(KEEP):
        mid = k * sum(full) / 2 + (1 - k) * 0.01; width = ((k * (full[1] - full[0]) / 4) ** 2 + 0.76 * k * (1 - k) / share + 0.003 ** 2) ** 0.5; fits.append((abs(score - mid) / width, STEPS[n], round(mid, 3), round(width, 4)))
    return sorted(fits)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for f in meaning(float(sys.argv[1]))[:3]: print(f"{f[1]}: {f[0]:.1f} widths away from {f[2]}")
        sys.exit()
    import numpy as np
    labels = [f"{c}-{i}" for c, k in (("claude", 5), ("gpt", 4), ("gemini", 3), ("glm", 2), ("kimi", 2), ("qwen", 2)) for i in range(k)]; r = np.random.default_rng(0); wrong = total = 0; worst = {}
    for _ in range(40):
        p = r.dirichlet(np.full(18, 20)); y = r.choice(18, 4000, p=p); s = r.uniform(0.74, 0.78); ids = [f"{x:012x}" for x in r.integers(0, 2**48, 4000)]; public = r.random(4000) < 1 / 3
        a = np.where(r.random(4000) < s, y, (y + r.integers(1, 18, 4000)) % 18); answers = [labels[i] for i in a]
        for n, k in enumerate(KEEP):
            new = np.array([labels.index(m) for m in (spoil(ids, answers, labels, k) if n else answers)]); score = np.mean([(new[public & (y == c)] == c).mean() for c in range(18)])
            got = meaning(score)[0][1]; total += 1; wrong += got != STEPS[n]; worst.setdefault(STEPS[n], []).append((round(float(score), 3), got))
    for n in STEPS: v = [x[0] for x in worst[n]]; print(f"{n:24s} scores {min(v):.3f} to {max(v):.3f}, read wrongly {sum(x[1] != n for x in worst[n])} of {len(v)}")
    print("read wrongly:", wrong, "of", total)
    assert failed({"groups": True, "readers": list(READERS), "own": 2, "glm": True, "kimi": True, "gpt": True, "atlas": True}, LAST) == []
    assert failed({"groups": True, "readers": list(READERS[:2]), "own": 2, "glm": True}, "03_prefix") == [4, 5, 7, 8, 9]

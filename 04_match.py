"""The fingerprint test: given a recording, whose stored template does it match best?

Run:  uv run python 04_match.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
file = np.load(HERE / "features" / "tiny.npz")
person, session, task = file["info"].T
KINDS = ("bands", "model", "scramble")
TASKS = ("nback", "motorimagery")


def match(feats, store, test, windows=22):
    """Compare `test` recordings with `store` recordings. Returns {person: (hits, tries)}.

    store, test: lists of (recording index, which windows to use)
    """
    names = np.array([person[i] for i, _ in store])
    templates = np.stack([feats[i][w].mean(0) for i, w in store])
    # Put every number on the same scale, using ONLY the stored session (never the test one).
    mean, spread = templates.mean(0), templates.std(0) + 1e-9
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    templates = unit((templates - mean) / spread)
    score = {}
    for i, w in test:
        if person[i] not in names:
            continue                                   # no template stored, so no fair try
        x = feats[i][w]
        # group windows: 22 -> one guess from the whole recording; 1 -> a guess every 8 seconds
        x = np.stack([x[k:k + windows].mean(0) for k in range(0, len(x) - windows + 1, windows)])
        guess = names[(unit((x - mean) / spread) @ templates.T).argmax(1)]
        h, t = score.get(person[i], (0, 0))
        score[person[i]] = (h + (guess == person[i]).sum(), t + len(guess))
    return score


def test(feats, kind, windows=22):
    """Run one experiment over every pair of sessions and pool the results per person."""
    total, everything = {}, np.arange(22)
    def add(s):
        for p, (h, t) in s.items():
            a, b = total.get(p, (0, 0)); total[p] = (a + h, b + t)
    for a in np.unique(session):
        for ta in TASKS:
            here = np.where((session == a) & (task == ta))[0]
            if kind == "same recording":               # store the first half, test the second half
                add(match(feats, [(i, everything[:11]) for i in here], [(i, everything[11:]) for i in here], min(windows, 11)))
                continue
            for b in np.unique(session):
                for tb in TASKS:
                    if (b == a) == (kind != "same session, other task") or (ta == tb) != (kind == "other session, same task"):
                        continue
                    there = np.where((session == b) & (task == tb))[0]
                    add(match(feats, [(i, everything) for i in here], [(i, everything) for i in there], windows))
    return total


def summary(total, rng):
    """Average accuracy over people, with a 95% range from re-drawing people at random."""
    acc = np.array([h / t for h, t in total.values()])
    boot = rng.choice(acc, (4000, len(acc))).mean(1)
    return acc.mean(), *np.percentile(boot, [2.5, 97.5])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("pure guessing would score about 4% (1 in 25)\n")
    results = {}
    for windows, label in ((22, "one guess from the full ~3 minutes"), (1, "one guess from just 8 seconds")):
        print(f"{label}\n{'':28s}" + "".join(f"{k:>22s}" for k in KINDS))
        for kind in ("same recording", "same session, other task", "other session, same task", "other session, other task"):
            line = [summary(test(file[k], kind, windows), rng) for k in KINDS]
            results[f"{windows}|{kind}"] = dict(zip(KINDS, line))
            print(f"{kind:28s}" + "".join(f"{m:10.0%} ({lo:.0%}-{hi:.0%})".rjust(22) for m, lo, hi in line))
        print()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "match.json").write_text(json.dumps(results, indent=1))

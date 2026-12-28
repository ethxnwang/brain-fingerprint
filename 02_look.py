"""Look at the data before trusting it: plot one recording, then health-check them all.

Run:  uv run python 02_look.py
"""
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

mne.set_log_level("ERROR")
HERE = Path(__file__).parent


def check(path):
    raw = mne.io.read_raw_edf(path, preload=True)
    x = raw.get_data() * 1e6                              # volts -> microvolts
    y = mne.filter.filter_data(x, raw.info["sfreq"], 1, 40)
    sub, ses, task = re.match(r"(sub-\d+)_(ses-\d+)_task-(\w+)_eeg", path.stem).groups()
    # A signature of the actual samples, to spot one recording saved under two names.
    chunks = {np.round(x[:3, i:i + 50], 3).tobytes() for i in range(5000, 45000, 1000) if x.shape[1] > i + 50}
    return dict(name=path.stem, sub=sub, ses=ses, task=task, sfreq=raw.info["sfreq"],
                secs=x.shape[1] / raw.info["sfreq"], chans=tuple(raw.ch_names),
                std=np.median(y.std(1)), flat=[c for c, s in zip(raw.ch_names, y.std(1)) if s < 0.1],
                loud=[c for c, s in zip(raw.ch_names, y.std(1)) if s > 100],
                nan=int(np.isnan(x).sum()), chunks=chunks, start=x[:3, 5000:9000])


if __name__ == "__main__":
    files = sorted((HERE / "data").glob("*.edf"))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(check, files, chunksize=4))

    print("recordings:", len(rows), "| people:", len({r["sub"] for r in rows}))
    print("sampling rate:", Counter(round(r["sfreq"], 2) for r in rows).most_common(4))
    print("length (s):", Counter(round(r["secs"]) for r in rows).most_common(6))
    print("electrode sets:", Counter(len(r["chans"]) for r in rows), "| distinct:", len({r["chans"] for r in rows}))
    s = np.array([r["std"] for r in rows])
    print("typical size (uV): min %.1f, middle %.1f, max %.1f" % (s.min(), np.median(s), s.max()))
    print("missing values:", sum(r["nan"] for r in rows))
    print("recordings with flat electrodes:", sum(bool(r["flat"]) for r in rows), Counter(c for r in rows for c in r["flat"]).most_common(6))
    print("recordings with very loud electrodes:", sum(bool(r["loud"]) for r in rows))
    per = defaultdict(set)
    for r in rows:
        per[r["task"], r["sub"]].add(r["ses"])
    for t in ("nback", "motorimagery"):
        print(t, "people by number of sessions:", Counter(len(v) for (k, _), v in per.items() if k == t))
    reused = [(a["name"], b["name"]) for i, a in enumerate(rows) for b in rows[i + 1:] if len(a["chunks"] & b["chunks"]) > 2]
    print("recordings sharing identical samples:", len(reused), reused[:8])

    raw = mne.io.read_raw_edf(files[0], preload=True).filter(1, 40)
    pick = ["FP1", "Fz", "Cz", "Pz", "Oz"]
    seg = raw.get_data(pick, tmin=60, tmax=70) * 1e6
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (name, line) in enumerate(zip(pick, seg)):
        ax.plot(np.linspace(0, 10, line.size), line - i * 80, lw=0.7, color="#2a5d9f")
    ax.set_yticks([-i * 80 for i in range(5)], [f"{n}" for n in ("FP1 (forehead)", "Fz (front)", "Cz (top)", "Pz (back-top)", "Oz (back)")])
    ax.set(xlabel="seconds", title=f"Ten seconds of real EEG: {files[0].stem[:14]}, memory task (rows 80 µV apart)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / "raw_eeg.png", dpi=130)

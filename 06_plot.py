"""Draw the main result.   Run:  uv run python 06_plot.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
res = json.loads((HERE / "results" / "match.json").read_text())
rows = [("same recording", "Same recording\n(too easy)"),
        ("other session, same task", "Another repeat,\nsame task"),
        ("other session, other task", "Another repeat,\ndifferent task")]
kinds = [("model", "Universal Brain (tiny)", "#257de0"),
         ("bands", "Classic brain-rhythm method", "#f47230"),
         ("scramble", "Universal Brain, learning scrambled", "#00b894")]
ink, soft = "#191919", "#666666"

fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
for j, (key, label, color) in enumerate(kinds):
    for i, (row, _) in enumerate(rows):
        mean, lo, hi = (100 * v for v in res[f"22|{row}"][key])
        x = i + (j - 1) * 0.27
        ax.bar(x, mean, width=0.24, color=color, label=label if i == 0 else None)
        ax.plot([x, x], [lo, hi], color=ink, lw=1.1)
        ax.text(x, hi + 2, f"{mean:.0f}%", ha="center", color=ink, fontsize=10)
ax.axhline(4, color=soft, lw=1, ls=(0, (4, 3)))
ax.text(2.47, 5.5, "guessing 4%", ha="left", color=soft, fontsize=9)
ax.set_xticks(range(3), [r[1] for r in rows], color=ink, fontsize=10)
ax.set(ylim=(0, 112), xlim=(-0.5, 2.85), yticks=range(0, 101, 25))
ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)], color=soft)
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
fig.suptitle("How often the right person was picked from their EEG", x=0.06, y=0.98, ha="left", color=ink, fontsize=13)
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.05, 0.935), ncol=3, frameon=False, fontsize=9.5)
fig.text(0.06, 0.012, "About 25 people, one sitting each, so the EEG cap probably stayed on. Lines show the 95% range across people.", color=soft, fontsize=8.5)
fig.tight_layout(rect=(0, 0.035, 1, 0.9))
fig.savefig(HERE / "results" / "fingerprint.png")

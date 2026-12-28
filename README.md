# Brain fingerprint (warm-up project)

**Question:** can Meta's Universal Brain model recognize a person from their EEG?

**Answer:** yes, within one sitting. Given about 3 minutes of EEG, it picked the right person out of about 25 in **77%** of tries when they repeated the same task, and **58%** when the task changed. Guessing would score 4%.

**What this does not show:** that it recognizes *brains* across days. All of a person's recordings came from one sitting, so the cap probably stayed on. Some of the "fingerprint" may be how the cap sat on that head.

![Main result](results/fingerprint.png)

| Right person picked (full recording) | Universal Brain | Classic rhythms | Scrambled model |
|---|---|---|---|
| Same recording, split in half (too easy) | 95% | 92% | 17% |
| Another repeat, same task | **77%** (67–85) | 60% (51–69) | 26% (18–34) |
| Another repeat, different task | **58%** (45–71) | 41% (29–54) | 18% (10–28) |

Brackets are 95% ranges across people.

## What survived attack, and what didn't

- **Scoring code is sound.** With random owners, accuracy fell to 4.4%.
- **The model's lead is not luck.** It beat the classic method by 16 points (range 9 to 24) on the same task: better for 17 people, worse for 2.
- **Meta's training matters.** Scrambling the model's learned weights dropped it from 77% to 26%.
- **The model had not seen this dataset.** Meta's config leaves it out of training, as a benchmark.
- **The fingerprint is spread across all rhythms.** Any single one scores 47–58%, including the fast one that often reflects muscle and electrical noise.
- **"Different session" is weaker than it sounds.** The [paper](https://arxiv.org/html/2603.22933) says the three sessions were one sequence repeated three times, with at least 2 minutes of rest. Electrode resting voltages agree: they match 0.97 across a person's sessions, and 0.11 between people.

## Problems found in the data

Dataset: [ds007554](https://openneuro.org/datasets/ds007554) (CC0), 169 recordings from two of its seven tasks.

1. **Five "people" have no brain signal.** Every sub-009 to sub-013 file I downloaded holds a square wave of about 2 Hz on all electrodes, probably an amplifier test signal. The paper says EEG for sub-010 to sub-014 was unusable and *not provided*. So the files are there, and the numbering looks shifted by one. Worth reporting to the authors.
2. **Nearly every file crashes to its minimum in the last second.** I cut it off before filtering.
3. **Dates inside the files are export dates,** not recording dates.

That leaves 25 people. Of those, sub-008 has only one session, so 24 are scored across sessions.

## Run it

You need [uv](https://docs.astral.sh/uv/). The first run also downloads the model.

```bash
uv run python 00_smoke_test.py
```

Then `01_download.py` (0.6 GB), `02_look.py`, `03_features.py` (about 2 minutes), `04_match.py`, `05_try_to_break_it.py` and `06_plot.py`, in the same way.

## Credits and licences

- **My code:** [MIT](LICENSE).
- **Data:** [ds007554](https://openneuro.org/datasets/ds007554) by Zaineb Ajra and colleagues, CC0.
- **Model:** [Universal Brain](https://github.com/facebookresearch/universal-brain) by Meta. The code is MIT, but the weights are for **non-commercial use only** (CC BY-NC 4.0).

For research only.

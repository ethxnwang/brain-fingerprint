"""Turn each recording into numbers that might identify a person.

Three kinds of numbers, all computed from the SAME cleaned signal so the contest is fair:
  model   : Universal Brain (tiny) embedding, 192 numbers per 8-second window
  scramble: the same model with its learned weights shuffled. If this does as well as
            "model", then Meta's training added nothing.
  bands   : the classic method. How strong is each brain rhythm at each electrode?
            5 rhythms x 32 electrodes = 160 numbers
Run:  uv run python 03_features.py
"""
import logging
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import torch
from universal_brain import load_encoder, load_processor

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)
mne.set_log_level("ERROR")

HERE = Path(__file__).parent
# These five hold an amplifier test signal (a square wave), not brain activity. See 02_look.py.
NOT_BRAIN = {f"sub-{i:03d}" for i in range(9, 14)}
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
STARTS = np.arange(5, 5 + 22 * 8, 8.0)  # 22 windows of 8 s, all inside the 3-minute task


def load(path):
    raw = mne.io.read_raw_edf(path, preload=True)
    raw.drop_channels(["Status"])                             # not an electrode
    raw.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})         # the spelling the montage expects
    raw.set_montage("colin27_1020")                           # raises an error if a name is unknown
    return raw.crop(20, 210)                                  # cut off the crash at the end


def band_power(x, rate=200):
    """log power per electrode and rhythm: (windows, 32 * 5)."""
    x = (x - x.mean(-1, keepdims=True)) * np.hanning(x.shape[-1])
    power = np.abs(np.fft.rfft(x)) ** 2
    hz = np.fft.rfftfreq(x.shape[-1], 1 / rate)
    out = [np.log(power[..., (hz >= lo) & (hz < hi)].mean(-1) + 1e-12) for lo, hi in BANDS.values()]
    return np.stack(out, -1).reshape(len(x), -1)


def scramble(encoder, seed=0):
    """Shuffle the values inside every weight table: same sizes, learning destroyed."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in encoder.parameters():
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=rng)].view_as(p))
    return encoder


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_encoder("tiny", device="eeg", progress=False).eval().to(device)
    broken = scramble(load_encoder("tiny", device="eeg", progress=False).eval()).to(device)
    files = [f for f in sorted((HERE / "data").glob("*.edf")) if f.name[:7] not in NOT_BRAIN]
    rows, feats = [], {"model": [], "scramble": [], "bands": []}
    for n, path in enumerate(files):
        # A new processor each time: it never forgets old recordings (a known bug), wasting memory.
        inputs = load_processor("tiny", device="eeg")(load(path), starts=list(STARTS), duration=8)
        with torch.no_grad():
            tokens = model(**inputs)
            feats["model"].append(tokens.mean(1).numpy())
            feats["scramble"].append(broken(**inputs).mean(1).numpy())
        feats["bands"].append(band_power(inputs["x"].numpy().astype(float)))
        if n == 0:
            print("electrodes:", inputs["x"].shape[1], "| ignored by the model:",
                  int((tokens.abs().sum(-1) == 0).any(0).sum()), "tokens")
        rows.append(re.match(r"(sub-\d+)_(ses-\d+)_task-(\w+)_eeg", path.stem).groups())
    feats = {k: np.stack(v) for k, v in feats.items()}        # (recordings, windows, numbers)
    assert all(np.isfinite(v).all() for v in feats.values())
    (HERE / "features").mkdir(exist_ok=True)
    np.savez(HERE / "features" / "tiny.npz", info=np.array(rows), **feats)
    print({k: v.shape for k, v in feats.items()}, "| people:", len({r[0] for r in rows}))

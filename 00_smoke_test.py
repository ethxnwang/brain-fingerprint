"""Milestone 0: does the model run on this Mac, and how fast?

We use random noise, not brain data. If this fails, the setup is broken.
Run:  uv run python 00_smoke_test.py
"""
import time

import mne
import numpy as np
import torch
from universal_brain import load_encoder, load_processor

mne.set_log_level("ERROR")

# 1. Make 60 seconds of fake EEG: 8 electrodes, 250 measurements per second.
#    EEG is tiny, so values are around 0.00001 volts (10 microvolts).
names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
raw = mne.io.RawArray(signal, mne.create_info(names, 250.0, "eeg"))

# 2. Tell the software where each electrode sits on the head. The model needs this.
raw.set_montage("colin27_1020")

# 3. The processor cleans the signal exactly as Meta did in training.
#    The encoder is the brain model itself.
processor = load_processor("tiny", device="eeg")
encoder = load_encoder("tiny", device="eeg", progress=False).eval()
inputs = processor(raw, starts=[0, 8, 16, 24], duration=8)  # four 8-second windows
print("signal going in :", tuple(inputs["x"].shape), "= windows, electrodes, samples")

# 4. Time it on the processor (cpu) and on Apple's GPU (mps).
for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    try:
        encoder.to(device)
        with torch.no_grad():
            encoder(**inputs)  # first run is slow (warm-up), so don't time it
            start = time.perf_counter()
            for _ in range(5):
                tokens = encoder(**inputs)
            ms = (time.perf_counter() - start) / (5 * len(tokens)) * 1000
        ok = bool(torch.isfinite(tokens).all()) and bool((tokens.abs().sum(-1) > 0).all())
        print(f"{device}: {ms:.1f} ms per window | tokens {tuple(tokens.shape)} | all valid: {ok}")
    except Exception as error:
        print(f"{device}: failed ({type(error).__name__}: {str(error)[:200]})")

# 5. Average the tokens to get one list of numbers per window: the "embedding".
print("embedding       :", tuple(tokens.mean(dim=1).shape), "= windows, numbers")

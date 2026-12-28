"""Try to prove the fingerprint result wrong. A result is only as good as the attacks it survives.

Run:  uv run python 05_try_to_break_it.py
"""
import importlib

import numpy as np

m = importlib.import_module("04_match")
rng = np.random.default_rng(1)
SAME, CROSS = "other session, same task", "other session, other task"
acc = lambda feats, kind: np.mean([h / t for h, t in m.test(feats, kind).values()])

print("ATTACK 1. Is the scoring code broken? Give recordings random owners; it must fall to about 4%.")
real = m.person.copy()
fake = []
for _ in range(100):
    for s in np.unique(m.session):               # shuffle owners within each session and task
        for t in m.TASKS:
            i = np.where((m.session == s) & (m.task == t))[0]
            m.person[i] = rng.permutation(real[i])
    fake.append(acc(m.file["model"], SAME))
m.person[:] = real
print(f"   real owners {acc(m.file['model'], SAME):.0%} | random owners {np.mean(fake):.1%} (highest of 100: {max(fake):.0%})\n")

print("ATTACK 2. Is the model's lead over the classic method just luck? Compare them person by person.")
for kind in (SAME, CROSS):
    a, b = m.test(m.file["model"], kind), m.test(m.file["bands"], kind)
    d = np.array([a[p][0] / a[p][1] - b[p][0] / b[p][1] for p in a])
    lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
    print(f"   {kind:26s} lead {d.mean():+.0%} (range {lo:+.0%} to {hi:+.0%}); better for {(d > 0).sum()} people, worse for {(d < 0).sum()}")

print("\nATTACK 3. Which rhythm carries the identity? Fast 'gamma' is often muscle and electrical noise.")
bands = m.file["bands"].reshape(*m.file["bands"].shape[:2], 32, 5)
for k, name in enumerate(("delta 1-4 Hz", "theta 4-8", "alpha 8-13", "beta 13-30", "gamma 30-45")):
    print(f"   only {name:13s} {acc(bands[..., k], SAME):.0%} same task | {acc(bands[..., k], CROSS):.0%} other task")
low = bands[..., :3].reshape(*bands.shape[:2], -1)
print(f"   all below 13 Hz    {acc(low, SAME):.0%} same task | {acc(low, CROSS):.0%} other task")

print("\nATTACK 4. Is it a few easy people? Matches per person, other session and same task:")
s = m.test(m.file["model"], SAME)
print("   " + "  ".join(f"{p[-3:]}:{h}/{t}" for p, (h, t) in sorted(s.items())))

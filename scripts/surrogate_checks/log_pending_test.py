"""Does hallucinating a pending config (Kriging believer) push TabPFN-3.5's next UCB pick away from it?

Synthetic data shaped like the log variant's: [Time, R_before, 3 HPs] in [0, 1], y peaked at HPs = 0.3.
The same 10k candidates are scored before and after adding the first pick as a pending config.
Run from the repo root: PYTHONPATH=. python scripts/surrogate_checks/log_pending_test.py
"""
import time

import numpy as np

from src.algorithms.tabpfn_utils import fit_with_pending, make_tabpfn_regressor

rng = np.random.default_rng(0)
n, n_hp = 200, 3
X = rng.uniform(size=(n, 2 + n_hp))
y = -10 * ((X[:, 2:] - 0.3) ** 2).sum(axis=1) + rng.normal(0, 0.1, n)
y = (y - y.mean()) / y.std()
fixed = np.array([0.9, 0.5])
cand = np.hstack((np.tile(fixed, (10_000, 1)), rng.uniform(size=(10_000, n_hp))))


def ucb(pending=None):
    model = fit_with_pending(make_tabpfn_regressor({"model_version": "v3.5"}), X, y, pending)
    return np.concatenate([model.predict(cand[i:i + 1000], output_type="quantiles", quantiles=[0.84])[0]
                           for i in range(0, len(cand), 1000)])


t0 = time.time()
before = ucb()
first = int(np.argmax(before))
after = ucb(cand[first:first + 1])
second = int(np.argmax(after))
dist = np.linalg.norm(cand[second, 2:] - cand[first, 2:])
near = np.linalg.norm(cand[:, 2:] - cand[first, 2:], axis=1) < 0.1   # candidates around the first pick
print(f"first pick HPs {np.round(cand[first, 2:], 3)} (optimum at 0.3)")
print(f"UCB at first pick: {before[first]:.3f} -> {after[first]:.3f} after hallucinating it")
print(f"mean UCB within 0.1 of it ({near.sum()} cands): {before[near].mean():.3f} -> {after[near].mean():.3f}; "
      f"elsewhere: {before[~near].mean():.3f} -> {after[~near].mean():.3f}")
print(f"second pick HPs {np.round(cand[second, 2:], 3)}, same as first: {second == first}, distance {dist:.3f}")
print(f"({time.time() - t0:.0f}s)")

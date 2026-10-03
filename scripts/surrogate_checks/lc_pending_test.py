"""Hallucinating pending configs in the learning-curve (LC) variants: LC-TabPFN (TabPFN-3.5) and LCBO (FT-PFN).

Synthetic LC data ([curve id, time, 3 HPs] -> reward, peaked at HPs = 0.3). The best curve is cloned and
10k candidates are scored one step ahead. The first pick is then hallucinated as pending and the same
candidates are rescored, once under a fresh curve id (what the schedulers do) and, for comparison, under
the cloned curve's id. Also checks what LCBO does when all rewards are equal.
Run from the repo root (FT-PFN loads ./.model): PYTHONPATH=. python scripts/surrogate_checks/lc_pending_test.py
"""
import numpy as np
import torch

import ifbo
from ifbo import PredictionResult
from src.algorithms.algorithm_utils import encode_pending
from src.algorithms.lc_pb2 import add_hallucinated_pending
from src.algorithms.tabpfn_utils import fit_with_pending, make_tabpfn_regressor, predict_ucb

torch.set_grad_enabled(False)
rng = np.random.default_rng(0)
n_curves, n_hp = 24, 3
times = np.linspace(0.05, 0.9, 10)
H = rng.uniform(size=(n_curves, n_hp))


def value(h, t):
    return 0.8 * (1 - np.exp(-4 * t)) * np.exp(-8 * ((h - 0.3) ** 2).sum(-1))


rows, ys = [], []
for c in range(n_curves):
    for t in times[:rng.integers(3, 11)]:
        rows.append([c, t, *H[c]])
        ys.append(value(H[c], t) + rng.normal(0, 0.01))
X, y = np.array(rows, dtype=np.float32), np.clip(np.array(ys, dtype=np.float32), 0, 1)   # FT-PFN needs y in [0, 1]
base = int(np.argmax(value(H, times[-1])))
fixed = np.array([base, 1.0])
cand = np.hstack((np.tile(fixed, (10_000, 1)), rng.uniform(size=(10_000, n_hp)))).astype(np.float32)
unit_bounds = np.array([[0.] * n_hp, [1.] * n_hp])   # HPs already in [0, 1]


def pending_rows(first, fresh_id):
    return encode_pending(cand[first:first + 1, 2:], fixed, unit_bounds, np.array([], dtype=int),
                          first_new_curve_id=X[:, 0].max() + 1 if fresh_id else None).astype(np.float32)


def ucb_tabpfn(pending=None):
    model = fit_with_pending(make_tabpfn_regressor({"model_version": "v3.5"}), X, y, pending)
    return predict_ucb(model, cand)


ftpfn = ifbo.surrogate.FTPFN(version="0.0.1", device="cpu")


def ucb_ftpfn(pending=None, y_train=y):
    Xt, yt = torch.tensor(X), torch.tensor(y_train)
    if pending is not None:
        Xt, yt = add_hallucinated_pending(ftpfn, Xt, yt, torch.tensor(pending))
    out = ftpfn(x_train=Xt.clone(), y_train=yt.clone(), x_test=torch.tensor(cand))
    return PredictionResult(logits=out, criterion=ftpfn.model.criterion).ucb().numpy()


def report(name, ucb):
    before = ucb()
    first = int(np.argmax(before))
    near = np.linalg.norm(cand[:, 2:] - cand[first, 2:], axis=1) < 0.1
    print(f"--- {name}: first pick HPs {np.round(cand[first, 2:], 3)} (optimum 0.3); UCB there {before[first]:.3f}")
    for label, fresh in (("fresh curve id", True), ("cloned curve's id", False)):
        after = ucb(pending_rows(first, fresh))
        second = int(np.argmax(after))
        dist = np.linalg.norm(cand[second, 2:] - cand[first, 2:])
        print(f"  pending under {label:17s}: UCB at first pick {after[first]:.3f}, "
              f"near it ({near.sum()}) {before[near].mean():.3f} -> {after[near].mean():.3f}, "
              f"elsewhere {before[~near].mean():.3f} -> {after[~near].mean():.3f}, "
              f"UCB spread (std) {before.std():.3f} -> {after.std():.3f}; second pick dist {dist:.3f}")


report("LC-TabPFN (TabPFN-3.5)", ucb_tabpfn)
report("LCBO (FT-PFN)", ucb_ftpfn)

# LCBO's min-max scaling turns equal rewards into 0/0 = NaN targets.
nan_ucb = ucb_ftpfn(y_train=np.full_like(y, np.nan))
print(f"--- LCBO with NaN targets (all rewards equal): UCB all NaN: {bool(np.isnan(nan_ucb).all())}, "
      f"argmax: {int(np.argmax(nan_ucb))}")

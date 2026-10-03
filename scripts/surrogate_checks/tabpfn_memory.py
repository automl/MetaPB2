"""Peak memory and time of one TabPFN surrogate call on CPU: fit on n_train rows, predict 10k candidates.

Usage, from the repo root on a compute node (one fresh process per measurement, so ru_maxrss is clean):
    PYTHONPATH=. python scripts/surrogate_checks/tabpfn_memory.py <full|chunk<N>> <n_train>
"""
import resource
import sys
import time

import numpy as np
import torch

from src.algorithms.tabpfn_utils import make_tabpfn_regressor

mode, n_train = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
X = rng.uniform(size=(n_train, 5)).astype(np.float32)   # 5 features, like [Time, R_before, 3 HPs]
y = rng.normal(size=n_train).astype(np.float32)
x_test = rng.uniform(size=(10_000, 5)).astype(np.float32)

t0 = time.time()
model = make_tabpfn_regressor({"model_version": "v3.5"})
model.fit(X, y)
t1 = time.time()
if mode == "full":
    ucb = model.predict(x_test, output_type="quantiles", quantiles=[0.84])[0]
else:
    size = int(mode.removeprefix("chunk"))
    ucb = np.concatenate([model.predict(x_test[i:i + size], output_type="quantiles", quantiles=[0.84])[0]
                          for i in range(0, len(x_test), size)])
t2 = time.time()
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
print(f"{mode:>10} n_train={n_train:5d} threads={torch.get_num_threads()}: fit {t1 - t0:5.1f}s, "
      f"predict {t2 - t1:6.1f}s, peak RSS {peak_gb:5.1f} GB, argmax {int(np.argmax(ucb))}, "
      f"ucb[:3] {np.round(ucb[:3], 4)}")

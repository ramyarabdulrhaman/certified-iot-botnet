"""Step 6. Descriptive statistics behind the certifiability bound: how much host-level evidence each attack type leaves."""
import json
from importlib import import_module
import numpy as np
from common import *

O = {}
for d in import_module("01_prepare_data").DEVICES:
    z = np.load(PROC / f"nbaiot_{d}.npz"); X, lab = z["X"], z["lab"]; w = X[:, [IX[f"H_L{l}_weight"] for l in LAM]]
    for t in np.unique(lab):
        q = w[lab == t]; O.setdefault(str(t), []).append([float(np.median(q[:, 2])), float(np.median(q[:, 4])), float((q[:, 4] < 1.001).mean()), float((q[:, 4] < 2.001).mean())])
S = {t: np.mean(v, 0).round(4).tolist() for t, v in O.items()}
json.dump(dict(columns=["median host weight, decay 1", "median host weight, decay 0.01", "share of rows with a single packet in the slowest host stream", "share with at most two"], mean_over_devices=S, per_device=O), open(RESULTS / "host_weight.json", "w"), indent=1)
for t, v in S.items(): print(t.ljust(18), v)

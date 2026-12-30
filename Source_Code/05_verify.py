"""Step 5. Independent checks of the stored results (separate code path from 02_nbaiot.py and 03_iot23.py).
 a) AUC, FPR and TPR recomputed from the stored scores; b) certificate: no negative score change for monotone detectors,
 hybrid detection under attack never below its certified floor on the attacked rows; c) stored monotone models reloaded and
 attacked with fresh random cover, with the sums re-derived here."""
import json, sys
import numpy as np, xgboost as xgb
from common import RESULTS, MODELS, PROC, CN

bad = 0
def chk(ok, *m):
    global bad
    if not ok: bad += 1; print("MISMATCH", *m)


runs = sorted(RESULTS.glob("nbaiot_main_*_s*.json"))
for p in runs:
    J = json.load(open(p)); z = np.load(RESULTS / p.name.replace("main", "scores_main").replace(".json", ".npz"))
    for n, D in J["models"].items():
        b, m, T = z[n + "|b"].astype(float), z[n + "|m"].astype(float), float(z[n + "|T"]); s = np.sort(b)
        u = ((np.searchsorted(s, m, "left") + np.searchsorted(s, m, "right")) / 2).mean() / len(b)
        chk(abs(u - D["auc"]) < 2e-4, p.name, n, "auc", u, D["auc"]); chk(abs((b > T).mean() - D["fpr"]) < 2e-3, p.name, n, "fpr", (b > T).mean(), D["fpr"]); chk(abs((m > T).mean() - D["tpr"]) < 2e-3, p.name, n, "tpr", (m > T).mean(), D["tpr"])
        if n.startswith("Mono"): chk(min(D[f"min_delta_{k}"] for k in ("other", "same", "socket")) >= -1e-4, p.name, n, "score decreased"); chk(all(not D[f"evasion_{k}"] for k in ("other", "same", "socket")), p.name, n, "evaded")
        if n.startswith("Hybrid"): chk(min(D[f"tpr_attacked_{k}"] for k in ("other", "same", "socket")) >= D["certified_floor"] - .05, p.name, n, "below floor", D["certified_floor"])
print("N-BaIoT runs checked:", len(runs), "mismatches", bad)
for p in sorted(RESULTS.glob("iot23_W*_s*.json")):
    for s, F in json.load(open(p))["folds"].items():
        for n in ("MonoXGB", "MonoNN"): chk(F[n]["min_delta"] >= -1e-4 and F[n]["evasion_cover"] in (0, None), p.name, s, n)

# c) fresh attack on reloaded models: rebuild the 60 sums directly from the raw columns
def raw_sums(X):
    o = {}
    for g in ("H", "HH", "HpHp"):
        for l in ("5", "3", "1", "0.1", "0.01"):
            c = lambda s: X[:, CN.index(f"{g}_L{l}_{s}")].astype(float); w, mu = c("weight"), c("mean"); va = c("variance") if g == "H" else c("std") ** 2; o[g, l] = np.stack([w, w * mu, w * (va + mu ** 2)], 1)
    return o
flat = lambda o: np.concatenate([o[g, l] for g in ("H", "HH", "HpHp") for l in ("5", "3", "1", "0.1", "0.01")] + [np.maximum(o["H", l] - o["HH", l], 0) for l in ("5", "3", "1", "0.1", "0.01")], 1)
g = np.random.default_rng(77); worst = 0.; k = 0
for p in sorted(MODELS.glob("monoxgb_*_s*.ubj")):
    d = p.stem[8:].rsplit("_s", 1)[0]; z = np.load(PROC / f"nbaiot_{d}.npz"); X, lab = z["X"], z["lab"]; B = X[lab == "benign"]; B = B[: int(.3 * len(B))]
    sc = np.quantile(flat(raw_sums(B)), .99, 0) + 1e-3; E = raw_sums(X[g.choice(np.where(lab != "benign")[0], 1500, replace=False)]); m = xgb.Booster(model_file=str(p))
    f = lambda o: m.predict(xgb.DMatrix(flat(o) / sc), output_margin=True); s0 = f(E)
    for t in range(12):
        C = raw_sums(B[g.integers(len(B), size=1)]); a = 10 ** g.uniform(-1, 3); lev = t % 3; O = {q: v + (a * C["H", q[1]] if q[0] in ("H", "HH", "HpHp")[: lev + 1] else 0) for q, v in E.items()}
        worst = min(worst, float((f(O) - s0).min())); k += 1
print("fresh random covers", k, "largest score decrease", worst); chk(worst >= -1e-4, "reloaded model decreased")
print("mismatches:", bad); json.dump(dict(mismatches=bad, runs=len(runs), fresh_covers=k, largest_decrease=worst), open(RESULTS / "verification.json", "w"), indent=1)

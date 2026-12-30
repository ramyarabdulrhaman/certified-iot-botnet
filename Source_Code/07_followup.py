"""Step 7. Post-hoc follow-up: hybrid of the monotone detector with the benign-only autoencoder (Hybrid-AE).
The idea came from the test results of steps 2 and 3, so it is exploratory. Stored MonoXGB models are reused, the autoencoder is
refitted with the original seeds, and all three detectors face the same newly drawn attacks. Usage: 07_followup.py nbaiot | iot"""
import json, sys
from importlib import import_module
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
from common import *

NAMES = ("AE-Benign", "MonoXGB", "Hybrid-AE")


def booster(p): m = xgb.XGBClassifier(); m.load_model(p); return lambda Z: m.predict(Z, output_margin=True)


def base(f, th, te, at):                                    # threshold and clean metrics
    T = np.quantile(f(th), .99, method="higher"); b, a = f(te), f(at)
    return T, dict(auc=float(roc_auc_score(np.r_[np.zeros(len(b)), np.ones(len(a))], np.r_[b, a])), fpr=float((b > T).mean()), tpr=float((a > T).mean()))


def nbaiot():
    M2 = import_module("02_nbaiot"); R = []
    for di, d in enumerate(M2.DEVICES):
        B, M, lab = M2.load(d); c, th, te = M2.split_benign(len(B)); ca = M2.scale_of(additive(B[c]))
        for seed in range(3):
            r = np.random.default_rng(90000 + 1000 * seed + di); fm0 = booster(MODELS / f"monoxgb_{d}_s{seed}.ubj"); fm = lambda Z: fm0(additive(Z) / ca)
            fa = ae_fit(B[c], seed)[1]; hy, cert = hybrid(fm, fa, B[th]); ev = np.concatenate([r.choice(np.where(lab == l)[0], M2.N_EVAL, replace=False) for l in np.unique(lab)]); E = M[ev]
            lib = cover_library(B[te], r); out = dict(device=d, seed=seed, models={}); att = {mo: [add_cover(E, np.broadcast_to(C, (len(E), 5, 3)), mo) for _, C in lib] for mo in ("other", "same", "socket")}
            for n, f in zip(NAMES, (fa, fm, hy)):
                T, D = base(f, B[th], B[te], M); s0 = f(E); D["tpr_eval"] = float((s0 > T).mean())
                for mo, L in att.items(): D[mo] = float((np.minimum(np.min([f(Z) for Z in L], 0), s0) > T).mean())
                D["worst"] = min(D[k] for k in att)
                if n == "Hybrid-AE": D["floor"] = float((cert(M) > T).mean())
                out["models"][n] = D
            R.append(out); print(d, seed, {n: (round(v["fpr"], 4), round(v["tpr_eval"], 3), round(v["worst"], 3)) for n, v in out["models"].items()}, flush=True)
    json.dump(R, open(RESULTS / "followup_nbaiot.json", "w"), indent=1)


def iot():
    M3 = import_module("03_iot23"); torch.set_num_threads(2); nA = len(M3.ADDN); R = []; part = lambda n: (int(.5 * n), int(.7 * n))
    for W in (60, 600):
        ATT, BEN, _ = M3.load(W); Fb = [np.stack([M3.agg(f) for f in L]) for L in BEN.values()]; Fa = {n: np.stack([M3.agg(f) for f in L]) for n, L in ATT.items()}
        tr = np.concatenate([F[:part(len(F))[0]] for F in Fb]); th = np.concatenate([F[slice(*part(len(F)))] for F in Fb]); te = np.concatenate([F[part(len(F))[1]:] for F in Fb])
        cov = [f for L in BEN.values() for f in L[part(len(L))[1]:]]
        for seed in range(5):
            fa = ae_fit(tr, seed, bs=64)[1]
            for si, s in enumerate(sorted(ATT)):
                r = np.random.default_rng(90000 + 100 * seed + 10 * si + W); fm0 = booster(MODELS / f"iot23_monoxgb_W{W}_{s}_s{seed}.ubj"); fm = lambda Z: fm0(Z[:, :nA]); hy, cert = hybrid(fm, fa, th)
                L = ATT[s]; ii = r.choice(len(L), min(60, len(L)), replace=False); pick = lambda k: [cov[i] for i in r.integers(len(cov), size=k)]
                covers = [None] + [M3.merge(*pick(k)) for k in (1, 1, 4, 4, 16, 16)] + [M3.heavy(r, 1), M3.heavy(r, 10), M3.merge(M3.heavy(r, 10), *pick(16))]
                G = np.empty((len(M3.SLOW), len(covers), len(ii), nA + len(M3.DERN)))
                for a, q in enumerate(M3.SLOW):
                    for b, i in enumerate(ii):
                        f = L[i]; mal = np.where(f["kind"] == 2)[0]; keep = mal[r.random(len(mal)) < 1 / q]
                        if len(keep) == 0: keep = mal[r.integers(len(mal), size=1)]
                        if len(keep) > 20000: keep = r.choice(keep, 20000, replace=False)
                        x = M3.take(f, np.sort(keep))
                        for c, C in enumerate(covers): G[a, c, b] = M3.agg(x if C is None else M3.merge(x, C))
                out = dict(window=W, seed=seed, capture=s, models={})
                for n, f in zip(NAMES, (fa, fm, hy)):
                    T, D = base(f, th, te, Fa[s]); S = f(G.reshape(-1, G.shape[-1])).reshape(G.shape[:3])
                    D["slow"] = [float((S[a, 0] > T).mean()) for a in range(len(M3.SLOW))]; D["slow_cover"] = [float((S[a].min(0) > T).mean()) for a in range(len(M3.SLOW))]
                    if n == "Hybrid-AE": D["floor"] = float((cert(G[0, 0]) > T).mean())
                    out["models"][n] = D
                R.append(out)
            print(W, seed, {n: [round(float(np.mean([q["models"][n][k][0] if k.startswith("slow") else q["models"][n][k] for q in R if q["window"] == W and q["seed"] == seed])), 3) for k in ("fpr", "slow", "slow_cover")] for n in NAMES}, flush=True)
    json.dump(R, open(RESULTS / "followup_iot23.json", "w"), indent=1)


if __name__ == "__main__": (nbaiot if sys.argv[1] == "nbaiot" else iot)()

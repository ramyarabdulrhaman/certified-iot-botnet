"""Step 3. IoT-23 device-window experiment: cover traffic, slowdown, and both combined.
Every manipulation is applied to the flow records and all features are then recomputed.
Usage: 03_iot23.py WINDOW_SECONDS SEED"""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import *

SLOW = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
MAXW = 300                                                  # attack windows kept per scenario
PORTS = {"telnet": (23, 2323), "web": (80, 81, 443, 8080, 8081), "dns_ntp": (53, 123)}
ADDN = ["flows", "tcp", "udp", "icmp", "dst", "dport", "dst_dport", "pkts", "bytes", "dur", "unanswered", "S0",
        "telnet", "web", "dns_ntp", "otherport", "max_per_dst", "max_per_dport", "ss_pkts"]
DERN = ["unans_ratio", "S0_ratio", "mean_bytes", "mean_pkts", "mean_dur", "dst_ratio", "dport_ratio", "H_dst", "H_dport", "iat_mean", "iat_std", "telnet_ratio", "udp_ratio"]
KEYS = ("ts", "dst", "dport", "proto", "dur", "opk", "oby", "rpk", "state", "kind")


def entropy(c): p = c / c.sum(); return float(-(p * np.log2(p)).sum())


def agg(f):
    """19 union-monotone aggregates followed by 13 conventional ratios and moments."""
    assert f["ts"].min() >= 0 and f["ts"].max() <= 600, "times must be relative to the window"
    n = len(f["ts"]); _, cd = np.unique(f["dst"], return_counts=True); _, cp = np.unique(f["dport"], return_counts=True)
    dd = len(np.unique(f["dst"] * 65536 + f["dport"])); u = (f["rpk"] == 0).sum(); s0 = (f["state"] == 1).sum()
    pc = [np.isin(f["dport"], v).sum() for v in PORTS.values()]; pr = [(f["proto"] == k).sum() for k in (0, 1, 2)]
    a = [n, *pr, len(cd), len(cp), dd, f["opk"].sum(), f["oby"].sum(), f["dur"].sum(), u, s0, *pc, n - sum(pc), cd.max(), cp.max(), (f["opk"] ** 2).sum()]
    g = np.diff(np.sort(f["ts"])) if n > 1 else np.zeros(1)
    d = [u / n, s0 / n, f["oby"].sum() / n, f["opk"].sum() / n, f["dur"].sum() / n, len(cd) / n, len(cp) / n, entropy(cd), entropy(cp), g.mean(), g.std(), pc[0] / n, pr[1] / n]
    return np.array(a + d, np.float64)


def take(f, i): return {k: v[i] for k, v in f.items()}
def merge(*fs): return {k: np.concatenate([f[k] for f in fs]) for k in KEYS}


def load(W):
    import pickle; cache = PROC / f"windows_W{W}.pkl"             # sampling uses a fixed generator, so all seeds share these windows
    if cache.exists(): return pickle.load(open(cache, "rb"))
    ATT, BEN, CNC = {}, {}, {}
    for p in sorted(PROC.glob("iot23_*.npz")):
        z = np.load(p); n = p.stem[6:].replace("CTU-IoT-Malware-Capture-", "M").replace("CTU-Honeypot-Capture-", "H")
        f = dict(ts=z["ts"], dst=(pd.util.hash_array(z["dst"].astype(object)) >> np.uint64(18)).astype(np.int64), dport=z["dport"].astype(np.int64),
                 proto=pd.Series(z["proto"]).map({"tcp": 0, "udp": 1, "icmp": 2}).fillna(3).to_numpy(np.int64), dur=z["dur"], opk=z["opk"], oby=z["oby"],
                 rpk=z["rpk"], state=(z["state"] == "S0").astype(np.int64), kind=z["kind"].astype(np.int64))
        f = take(f, np.argsort(f["ts"], kind="stable")); w = ((f["ts"] - f["ts"][0]) // W).astype(np.int64); f["ts"] = f["ts"] - f["ts"][0] - w * W   # time within the window, so that merged flows share one clock
        cut = np.r_[0, np.where(np.diff(w))[0] + 1, len(w)]; k = np.maximum.reduceat(f["kind"], cut[:-1])
        r = np.random.default_rng(0)
        for v, D in ((2, ATT), (1, CNC), (0, BEN)):
            i = np.where(k == v)[0]
            if v == 2 and len(i) > MAXW: i = np.sort(r.choice(i, MAXW, replace=False))
            if len(i) >= (10 if v != 0 else 20): D[n] = [{c: q[cut[j]:cut[j + 1]].copy() for c, q in f.items()} for j in i]   # copies, so the full log can be freed
    pickle.dump((ATT, BEN, CNC), open(cache, "wb")); return ATT, BEN, CNC


def heavy(r, k):
    """Synthetic benign-looking cover: k long answered HTTPS transfers to one host."""
    return dict(ts=np.sort(r.uniform(0, 1, k)), dst=np.full(k, 7, np.int64), dport=np.full(k, 443, np.int64), proto=np.zeros(k, np.int64), dur=np.full(k, 5.0),
                opk=np.full(k, 200.0), oby=np.full(k, 2.0e5), rpk=np.full(k, 200.0), state=np.zeros(k, np.int64), kind=np.zeros(k, np.int64))


if __name__ == "__main__":
    torch.set_num_threads(1); W, seed = int(sys.argv[1]), int(sys.argv[2]); r = np.random.default_rng(seed); t0 = time.time()
    ATT, BEN, CNC = load(W); nA = len(ADDN)
    Fb = {n: np.stack([agg(f) for f in L]) for n, L in BEN.items()}; Fa = {n: np.stack([agg(f) for f in L]) for n, L in ATT.items()}
    Fc = {n: np.stack([agg(f) for f in L[:400]]) for n, L in CNC.items()}
    part = lambda n: (int(.5 * n), int(.7 * n)); names = sorted(ATT)
    tr = np.concatenate([F[:part(len(F))[0]] for F in Fb.values()]); th = np.concatenate([F[slice(*part(len(F)))] for F in Fb.values()])
    te = np.concatenate([F[part(len(F))[1]:] for F in Fb.values()]); gt = np.concatenate([np.full(part(len(F))[0], i) for i, F in enumerate(Fb.values())])
    ben_tr = [f for L in BEN.values() for f in L[:part(len(L))[0]]]
    cov = [f for L in BEN.values() for f in L[part(len(L))[1]:]]
    out = dict(window=W, seed=seed, n_attack={k: len(v) for k, v in ATT.items()}, n_benign={k: len(v) for k, v in BEN.items()}, n_cnc={k: len(v) for k, v in CNC.items()}, folds={})
    for s in names:
        oth = [n for n in names if n != s]; X = np.concatenate([tr] + [Fa[n] for n in oth]); y = np.r_[np.zeros(len(tr), int), np.ones(len(X) - len(tr), int)]
        g = np.concatenate([gt] + [np.full(len(Fa[n]), 100 + i) for i, n in enumerate(oth)])
        # equal mass per source inside each class, then equal class mass
        w = np.zeros(len(y))
        for c in (0, 1):
            for u in np.unique(g[y == c]): w[g == u] = 1 / (g == u).sum() / len(np.unique(g[y == c]))
        w *= len(w) / w.sum()
        # adversarial training: benign cover merged into the training attack windows
        Xc = np.concatenate([np.stack([agg(merge(f, *[ben_tr[i] for i in r.integers(len(ben_tr), size=r.choice([1, 4, 16]))])) for f in ATT[n]]) for n in oth])
        A = slice(0, nA); one = np.ones(nA); no = len(oth); atk = [np.where(g == 100 + i)[0] for i in range(no)]; n0 = len(tr)
        Xall = np.concatenate([X, Xc]); cx = [q - n0 + len(X) for q in atk]                        # rows of the cover-merged copy of capture i
        SPEC = {"XGB-Full": ("x", slice(None), None, False), "XGB-AdvTrain": ("x", slice(None), None, True), "MLP-Full": ("n", slice(None), False, False),
                "XGB-Additive": ("x", A, None, False), "MonoXGB": ("x", A, one, False), "MonoNN": ("n", A, True, False)}

        def fit(spec, idx, cfg, sd):
            kind, sl, mono, adv = spec; ii_, yy, ww = idx, y[idx], w[idx]
            if adv: q = idx[y[idx] == 1]; ii_ = np.r_[idx, q - n0 + len(X)]; yy = np.r_[yy, np.ones(len(q), int)]; ww = np.r_[ww, w[q]]
            ww = np.where(yy == 1, ww / ww[yy == 1].sum(), ww / ww[yy == 0].sum()); ww *= len(ww) / 2 / 1.0
            Z = Xall[ii_][:, sl]
            return xgb_fit(Z, yy, ww, sd, mono=mono, cfg=cfg, jobs=1) if kind == "x" else nn_fit(Z, yy, ww, sd, mono=mono, epochs=40, bs=64, cfg=cfg)   # 64: the 600-s folds hold fewer than 512 rows
        P, chosen = {}, {}
        for n, sp in SPEC.items():                       # nested selection: hold out one training capture at a time, never the test capture
            grid = XGB_GRID if sp[0] == "x" else NN_GRID; sc = []
            for cfg in grid:
                v = []
                for i in range(no):
                    _, f = fit(sp, np.concatenate([np.arange(n0)] + [atk[j] for j in range(no) if j != i]), cfg, seed); t = np.quantile(f(th[:, sp[1]]), .99, method="higher")
                    v.append(((f(Xall[atk[i]][:, sp[1]]) > t).mean() + (f(Xall[cx[i]][:, sp[1]]) > t).mean()) / 2)
                sc.append(np.mean(v))
            chosen[n] = int(np.argmax(sc)); k, f = fit(sp, np.arange(len(X)), grid[chosen[n]], seed); P[n] = (f, sp[1])
            if n == "MonoXGB": k.save_model(MODELS / f"iot23_monoxgb_W{W}_{s}_s{seed}.ubj")
        fa, fu = P["MonoXGB"][0], P["XGB-Full"][0]; hy, cert = hybrid(lambda Z: fa(Z[:, A]), fu, th); P["Hybrid"] = (hy, slice(None)); hy2, _ = hybrid(lambda Z: fa(Z[:, A]), P["XGB-AdvTrain"][0], th); P["Hybrid-Adv"] = (hy2, slice(None))
        P["AE-Benign"] = (ae_fit(tr, seed, bs=64)[1], slice(None))   # benign training windows only
        bd = dominated(Fa[s][:, A], te[:, A]); out.setdefault("bound", {})[s] = float((bd <= .01).mean())
        out.setdefault("chosen", {})[s] = chosen
        L = ATT[s]; ii = r.choice(len(L), min(60, len(L)), replace=False)
        covers = [None] + [merge(*[cov[i] for i in r.integers(len(cov), size=k)]) for k in (1, 1, 4, 4, 16, 16)] + [heavy(r, 1), heavy(r, 10), merge(heavy(r, 10), *[cov[i] for i in r.integers(len(cov), size=16)])]
        G = np.empty((len(SLOW), len(covers), len(ii), nA + len(DERN)))
        for a, q in enumerate(SLOW):
            for b, i in enumerate(ii):
                f = L[i]; mal = np.where(f["kind"] == 2)[0]; keep = mal[r.random(len(mal)) < 1 / q]      # re-timing by q leaves on average 1/q of the flows in the window
                if len(keep) == 0: keep = mal[r.integers(len(mal), size=1)]
                if len(keep) > 20000: keep = r.choice(keep, 20000, replace=False)
                base = take(f, np.sort(keep))      # malicious flows only; background enters through the cover list
                for c, C in enumerate(covers): G[a, c, b] = agg(base if C is None else merge(base, C))
        D = {}
        for n, (f, sl) in P.items():
            T = np.quantile(f(th[:, sl]), .99, method="higher"); sb, sa = f(te[:, sl]), f(Fa[s][:, sl])
            S = f(G.reshape(-1, G.shape[-1])[:, sl]).reshape(G.shape[:3])
            det = S[0, 0] > T; ev = (S[0].min(0) <= T) & det
            D[n] = dict(auc=roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sa))], np.r_[sb, sa]), fpr=float((sb > T).mean()), tpr=float((sa > T).mean()), tpr_matched=float((sa > np.quantile(sb, .99, method="higher")).mean()),
                        evasion_cover=float(ev.sum() / det.sum()) if det.any() else None, n_det=int(det.sum()), n_eval=len(ii), min_delta=float((S - S[:, :1]).min()),
                        slow=[float((S[a, 0] > T).mean()) for a in range(len(SLOW))], slow_cover=[float((S[a].min(0) > T).mean()) for a in range(len(SLOW))],
                        cnc={k: float((f(v[:, sl]) > T).mean()) for k, v in Fc.items()})
        out["folds"][s] = D
    out["med_flows"] = {k: float(np.median(v[:, 0])) for k, v in Fa.items()}
    json.dump(out, open(RESULTS / f"iot23_W{W}_s{seed}.json", "w"), indent=1)
    print("W", W, "seed", seed, round(time.time() - t0), "s", out["n_attack"], out["n_benign"], out["med_flows"])
    for s, D in out["folds"].items():
        for n, v in D.items(): print(f"  {s:8s} {n:13s} auc {v['auc']:.3f} fpr {v['fpr']:.3f} tpr {v['tpr']:.3f} m {v['tpr_matched']:.3f} evas {v['evasion_cover']} slow {np.round(v['slow'], 2)} +cov {np.round(v['slow_cover'], 2)}")

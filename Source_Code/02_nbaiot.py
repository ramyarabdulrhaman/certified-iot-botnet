"""Step 2. N-BaIoT leave-one-device-out experiment with adaptive cover traffic.
Usage: 02_nbaiot.py DEVICE_INDEX SEED [ablation]"""
import json, sys, time
from importlib import import_module
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *

DEVICES = import_module("01_prepare_data").DEVICES
CHAN = [i for i, c in enumerate(CN) if c.startswith(("HH_L", "HpHp"))]
TARGET = 0.01                                               # nominal false-positive rate
N_EVAL = 150                                                # attack rows per type in the evasion search


def split_benign(n):                                        # chronological: commissioning, threshold, test
    return slice(0, int(.3 * n)), slice(int(.3 * n), int(.5 * n)), slice(int(.5 * n), n)


def load(d):
    z = np.load(PROC / f"nbaiot_{d}.npz"); X, lab = z["X"], z["lab"]; b = lab == "benign"
    return X[b], X[~b], lab[~b]


def scale_of(A):                                            # positive constants keep the certificate intact
    return np.quantile(A, .99, 0) + 1e-3


if __name__ == "__main__":
    di, seed, abl = int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) > 3
    d = DEVICES[di]; r = np.random.default_rng(1000 * seed + di); t0 = time.time()
    Xtr, Atr, Rtr, ytr, gtr, Ctr, gc, Hc, Ha, Ca = [], [], [], [], [], [], [], {}, {}, []
    for j, e in enumerate(DEVICES):
        if e == d: continue
        B, M, lab = load(e); c, _, _ = split_benign(len(B)); com, rest = B[c], B[c.stop:]
        rest = rest[r.choice(len(rest), min(20000, len(rest)), replace=False)]
        M = M[np.concatenate([r.choice(np.where(lab == l)[0], min(2000, (lab == l).sum()), replace=False) for l in np.unique(lab)])]
        V = np.concatenate([rest, M]); y = np.r_[np.zeros(len(rest), int), np.ones(len(M), int)]
        ca, cc = scale_of(additive(com)), scale_of(np.abs(com))
        lib = cover_library(com, r, 20); pick = r.integers(len(lib), size=len(M)); half = r.random(len(M)) < .5
        C = np.stack([lib[i][1] for i in pick])             # cover-augmented copies for adversarial training
        Mc = np.where(half[:, None], add_cover(M, C, "other"), add_cover(M, C, "same"))
        av = additive(V)
        f4 = np.float32                                     # both learners work in 32-bit precision internally
        Xtr.append((V / cc).astype(f4)); Atr.append((av / ca).astype(f4)); Rtr.append(av.astype(f4)); ytr.append(y); gtr.append(np.full(len(y), j))
        Ctr.append((Mc / cc).astype(f4)); gc.append(np.full(len(Mc), j)); Ca.append((additive(Mc) / ca).astype(f4))
        _, h, _ = split_benign(len(B)); h = B[h][:: max(1, (h.stop - h.start) // 5000)]; Hc[j], Ha[j] = h / cc, additive(h) / ca
    X, A, R, y, g = (np.concatenate(q) for q in (Xtr, Atr, Rtr, ytr, gtr)); w = balanced(y, g)
    B, M, lab = load(d); c, th, te = split_benign(len(B))
    ca, cc = scale_of(additive(B[c])), scale_of(np.abs(B[c]))
    conv, add = (lambda Z: Z / cc), (lambda Z: additive(Z) / ca); one = np.ones(A.shape[1])
    m = {}                                                  # name -> (scorer on raw 115-feature rows, fit seconds, bytes)

    def reg(n, f, prep, ts, sz): m[n] = (lambda Z: f(prep(Z)), time.time() - ts, sz)
    xs = lambda k: len(k.get_booster().save_raw("ubj")); ns = lambda k: 4 * sum(p.numel() for p in k.parameters())
    now = time.time
    Xc, Ac, gC = np.concatenate(Ctr), np.concatenate(Ca), np.concatenate(gc)
    # name -> (family, feature table, columns, monotone, adversarial training)
    SPEC = {"XGB-Full": ("x", "c", None, False, False), "XGB-Channel": ("x", "c", CHAN, False, False), "XGB-AdvTrain": ("x", "c", None, False, True),
            "MLP-Full": ("n", "c", None, False, False), "XGB-Additive": ("x", "a", None, False, False), "MonoXGB": ("x", "a", None, True, False), "MonoNN": ("n", "a", None, True, False)}

    def fit(sp, idx, cidx, cfg, sd):
        fam, tb, col, mono, adv = sp; Z, yy, gg = (X if tb == "c" else A)[idx], y[idx], g[idx]
        if adv: Z = np.concatenate([Z, Xc[cidx]]); yy = np.r_[yy, np.ones(len(cidx), int)]; gg = np.r_[gg, gC[cidx]]
        if col is not None: Z = Z[:, col]
        ww = balanced(yy, gg)
        return xgb_fit(Z, yy, ww, sd, mono=np.ones(Z.shape[1]) if mono else None, cfg=cfg) if fam == "x" else nn_fit(Z, yy, ww, sd, mono=mono, cfg=cfg)
    cf = RESULTS / f"nbaiot_config_{di}.json"
    if not abl and not cf.exists():                         # nested selection on two held-out TRAINING devices, 25% subsample
        ho = np.random.default_rng(di).choice(sorted(Hc), 2, replace=False); chosen = {}
        for n, sp in SPEC.items():
            grid = XGB_GRID if sp[0] == "x" else NN_GRID; pick = (lambda Z: Z[:, sp[2]]) if sp[2] is not None else (lambda Z: Z); sc = []
            T, TC, H = (X, Xc, Hc) if sp[1] == "c" else (A, Ac, Ha)
            for cfg in grid:
                v = []
                for q in ho:
                    i, k = np.where(g != q)[0], np.where(gC != q)[0]; _, f = fit(sp, i[::4], k[::4], cfg, seed)
                    t = np.quantile(f(pick(H[q])), 1 - TARGET, method="higher")
                    v.append(((f(pick(T[(g == q) & (y == 1)])) > t).mean() + (f(pick(TC[gC == q])) > t).mean()) / 2)
                sc.append(float(np.mean(v)))
            chosen[n] = [int(np.argmax(sc)), sc]
        json.dump(chosen, open(cf, "w"), indent=1)
    chosen = json.load(open(cf)); allr, allc = np.arange(len(y)), np.arange(len(Xc))
    if not abl:
        for n, sp in SPEC.items():
            t = now(); k, f = fit(sp, allr, allc, (XGB_GRID if sp[0] == "x" else NN_GRID)[chosen[n][0]], seed); col = sp[2]; base = conv if sp[1] == "c" else add
            reg(n, f, base if col is None else (lambda Z: conv(Z)[:, CHAN]), t, xs(k) if sp[0] == "x" else ns(k))
            if n == "MonoXGB": k.save_model(MODELS / f"monoxgb_{d}_s{seed}.ubj")
            if n == "MonoNN": torch.save(k.state_dict(), MODELS / f"mononn_{d}_s{seed}.pt")
        hy, cert = hybrid(m["MonoXGB"][0], m["XGB-Full"][0], B[th]); m["Hybrid"] = (hy, m["MonoXGB"][1] + m["XGB-Full"][1], m["MonoXGB"][2] + m["XGB-Full"][2])
        hy2, cert2 = hybrid(m["MonoXGB"][0], m["XGB-AdvTrain"][0], B[th]); m["Hybrid-Adv"] = (hy2, m["MonoXGB"][1] + m["XGB-AdvTrain"][1], m["MonoXGB"][2] + m["XGB-AdvTrain"][2])
        t = now(); k, f = ae_fit(B[c], seed); reg("AE-Benign", f, lambda Z: Z, t, ns(k))
    else:                                                   # ablation of the proposed detector
        G = np.array([a.split("_")[0] for a in AN]); mom = np.array([a.split("_")[-1] for a in AN])
        for n, keep in (("no rest-of-host sums", G != "REST"), ("no host-level sums", ~np.isin(G, ["H", "REST"])),
                        ("no channel/socket sums", ~np.isin(G, ["HH", "HpHp"])), ("packet weights only", mom == "w")):
            i = np.where(keep)[0]; t = now(); k, f = xgb_fit(A[:, i], y, w, seed, mono=np.ones(len(i)), cfg=XGB_GRID[chosen["MonoXGB"][0]])
            reg(n, f, lambda Z, i=i: add(Z)[:, i], t, xs(k))
        t = now(); k, f = xgb_fit(R, y, w, seed, mono=one, cfg=XGB_GRID[chosen["MonoXGB"][0]]); reg("no commissioning scale", f, additive, t, xs(k))
    types = np.unique(lab); lib = cover_library(B[te], r); kinds = np.array([a for a, _ in lib])
    ev = np.concatenate([r.choice(np.where(lab == l)[0], N_EVAL, replace=False) for l in types]); E = M[ev]; le = lab[ev]
    attacked = {mo: [add_cover(E, np.broadcast_to(C, (len(E), 5, 3)), mo) for _, C in lib] for mo in ("other", "same", "socket")}
    out = dict(device=d, seed=seed, n_train=len(y), n_test_benign=len(B[te]), n_test_attack=len(M), models={}); scores = {}
    dm = dominated(additive(E), additive(B[te][:: max(1, len(B[te]) // 4000)]))    # necessary condition for certified detection at 1% FPR
    out["bound"] = {l: float((dm[le == l] <= TARGET).mean()) for l in types}; out["bound_all"] = float((dm <= TARGET).mean())
    for n, (f, sec, size) in m.items():
        sh, sb, sm = f(B[th]), f(B[te]), f(M); T = np.quantile(sh, 1 - TARGET, method="higher")
        T1 = np.quantile(sb, 1 - TARGET, method="higher")   # diagnostic only: exact 1% FPR on test benign
        D = dict(auc=roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sm))], np.r_[sb, sm]), fpr=float((sb > T).mean()),
                 tpr=float((sm > T).mean()), tpr_at_1pct_testfpr=float((sm > T1).mean()),
                 tpr_by={l: float((sm[lab == l] > T).mean()) for l in types}, fit_s=sec, bytes=size)
        if n.startswith("Hybrid"): D["certified_floor"] = float(((cert if n == "Hybrid" else cert2)(M) > T).mean())
        s0 = f(E); det = s0 > T; D["n_eval"] = len(E); D["n_eval_detected"] = int(det.sum())
        for mo, L in attacked.items():
            S = np.stack([f(Z) for Z in L]); wst = np.minimum(S.min(0), s0); ev_ = wst <= T            # adaptive attacker: best option per row
            D[f"evasion_{mo}"] = float(ev_[det].mean()) if det.any() else None
            D[f"tpr_attacked_{mo}"] = float((~ev_).mean()); D[f"min_delta_{mo}"] = float((S - s0).min())
            D[f"evasion_{mo}_by_cover"] = {u: float((S[kinds == u].min(0)[det] <= T).mean()) for u in np.unique(kinds)} if det.any() else {}
            D[f"evasion_{mo}_by_attack"] = {l: [int((ev_ & det & (le == l)).sum()), int((det & (le == l)).sum())] for l in types}
        row = B[:1]; t = now(); [f(row) for _ in range(100)]; D["latency_ms_row"] = (now() - t) * 10
        out["models"][n] = D; scores[n + "|b"] = sb.astype(np.float32); scores[n + "|m"] = sm.astype(np.float32); scores[n + "|T"] = np.float32(T)
    tag = "abl" if abl else "main"
    json.dump(out, open(RESULTS / f"nbaiot_{tag}_{di}_s{seed}.json", "w"), indent=1)
    np.savez_compressed(RESULTS / f"nbaiot_scores_{tag}_{di}_s{seed}.npz", lab=lab, **scores)
    print(d, seed, round(now() - t0), "s")
    for n, v in out["models"].items():
        print(f"  {n:24s} auc {v['auc']:.4f} fpr {v['fpr']:.4f} tpr {v['tpr']:.4f} | attacked other {v['tpr_attacked_other']:.3f} same {v['tpr_attacked_same']:.3f} socket {v['tpr_attacked_socket']:.3f}")
    print("  certifiable upper bound", out["bound_all"], out["bound"])

"""Shared definitions: additive stream aggregates, cover traffic, models."""
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "Dataset" / "raw", ROOT / "Dataset" / "processed"
MODELS, RESULTS, FIGS, TABLES = ROOT / "Models", ROOT / "Results", ROOT / "Figures", ROOT / "Tables"
for p in (PROC, MODELS, RESULTS, FIGS, TABLES): p.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAM = ("5", "3", "1", "0.1", "0.01")                       # decay constants (1/s)

# ---------------------------------------------------------------- N-BaIoT columns
def conv_names():
    n = []
    for g in ("MI_dir", "H"): n += [f"{g}_L{l}_{s}" for l in LAM for s in ("weight", "mean", "variance")]
    n += [f"HH_L{l}_{s}" for l in LAM for s in ("weight", "mean", "std", "magnitude", "radius", "covariance", "pcc")]
    n += [f"HH_jit_L{l}_{s}" for l in LAM for s in ("weight", "mean", "variance")]
    n += [f"HpHp_L{l}_{s}" for l in LAM for s in ("weight", "mean", "std", "magnitude", "radius", "covariance", "pcc")]
    return n
CN = conv_names(); IX = {c: i for i, c in enumerate(CN)}

def sums(X, g, l):
    """(w, LS, SS) of stream group g at decay l, recovered from weight/mean/variance."""
    w, m = X[:, IX[f"{g}_L{l}_weight"]], X[:, IX[f"{g}_L{l}_mean"]]
    v = X[:, IX[f"{g}_L{l}_variance"]] if g in ("MI_dir", "H") else X[:, IX[f"{g}_L{l}_std"]] ** 2
    return w, w * m, w * (v + m * m)

AN = [f"{g}_L{l}_{s}" for g in ("H", "HH", "HpHp", "REST") for l in LAM for s in ("w", "ls", "ss")]
def additive(X):
    """60 additive aggregates: host, channel, socket and rest-of-host (= host - channel)."""
    X = X.astype(np.float64); S = {g: [np.stack(sums(X, g, l), 1) for l in LAM] for g in ("H", "HH", "HpHp")}
    R = [np.maximum(a - b, 0) for a, b in zip(S["H"], S["HH"])]
    return np.concatenate(S["H"] + S["HH"] + S["HpHp"] + R, 1)

def add_cover(X, C, mode):
    """Exact feature vector after merging cover traffic into the host stream.
    X: [n,115] conventional features; C: [n,5,3] cover sums (w,LS,SS) per decay;
    mode 'other' = cover goes to other hosts, 'same' = same host but another socket,
    'socket' = inside the attack socket itself."""
    Y = X.astype(np.float64).copy()
    for k, l in enumerate(LAM):
        c = C[:, k]
        for g in ("MI_dir", "H") + (("HH",) if mode != "other" else ()) + (("HpHp",) if mode == "socket" else ()):
            w, ls, ss = sums(Y, g, l); w2, l2, s2 = w + c[:, 0], ls + c[:, 1], ss + c[:, 2]
            m2 = l2 / w2; v2 = np.maximum(s2 / w2 - m2 * m2, 0)
            if g in ("HH", "HpHp"):
                m_old, v_old = Y[:, IX[f"{g}_L{l}_mean"]].copy(), Y[:, IX[f"{g}_L{l}_std"]] ** 2
                mg, rd = IX[f"{g}_L{l}_magnitude"], IX[f"{g}_L{l}_radius"]
                Y[:, mg] = np.sqrt(np.maximum(Y[:, mg] ** 2 - m_old ** 2, 0) + m2 ** 2)
                Y[:, rd] = np.sqrt(np.maximum(Y[:, rd] ** 2 - v_old ** 2, 0) + v2 ** 2)   # radius = sqrt(var_out^2 + var_in^2), verified on the data
                Y[:, IX[f"{g}_L{l}_std"]] = np.sqrt(v2)
                if g == "HH": Y[:, IX[f"HH_jit_L{l}_weight"]] = w2
            else:
                Y[:, IX[f"{g}_L{l}_variance"]] = v2
            Y[:, IX[f"{g}_L{l}_weight"]] = w2; Y[:, IX[f"{g}_L{l}_mean"]] = m2
    return Y

def cbr(rate, size):
    """Steady-state sums of a constant-rate stream (rate pkt/s, size bytes)."""
    w = np.array([1 / (1 - 2 ** (-float(l) / rate)) for l in LAM])
    return np.stack([w, w * size, w * size * size], 1)

def cover_library(B, r, n_rows=6):
    """Attacker's options: replayed benign traffic of the same device at several
    intensities, and synthetic constant-rate streams. Returns list of (label, [5,3])."""
    out = []; S = np.stack([np.stack(sums(B.astype(np.float64), "H", l), 1) for l in LAM], 1)
    for i in r.choice(len(B), n_rows, replace=False):
        for k in (1, 4, 16): out.append((f"replay x{k}", S[i] * k))
    for rate in (1, 10, 100, 1000):
        for size in (60, 590, 1514): out.append((f"cbr {rate}pps {size}B", cbr(rate, size)))
    return out

# ---------------------------------------------------------------- models
# identical search budget for every tree model and for every neural model
XGB_GRID = [dict(max_depth=6, learning_rate=0.15, min_child_weight=5, n_estimators=200), dict(max_depth=3, learning_rate=0.15, min_child_weight=1, n_estimators=200),
            dict(max_depth=8, learning_rate=0.10, min_child_weight=1, n_estimators=300), dict(max_depth=4, learning_rate=0.05, min_child_weight=1, n_estimators=400)]
NN_GRID = [dict(h=(128, 64), mult=1), dict(h=(64, 32), mult=1), dict(h=(128, 64), mult=3), dict(h=(256, 128, 64), mult=2)]

def xgb_fit(X, y, w, seed, mono=None, rounds=200, jobs=6, cfg=None):
    p = dict(n_estimators=rounds, max_depth=6, learning_rate=0.15, max_bin=512, tree_method="hist", subsample=0.8,
             colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, n_jobs=jobs, random_state=seed)
    p.update(cfg or {})
    if mono is not None: p["monotone_constraints"] = tuple(int(v) for v in mono)
    m = xgb.XGBClassifier(**p).fit(X, y, sample_weight=w)
    return m, lambda Z: m.predict(Z, output_margin=True)

class MLP(nn.Module):
    """mono=True: softplus-reparameterised non-negative weights and monotone activations,
    so the output is non-decreasing in every input."""
    def __init__(s, d, mono, h=(128, 64)):
        super().__init__(); s.mono = mono; z = (d, *h, 1)
        s.W = nn.ParameterList([nn.Parameter(torch.randn(b, a) * (0.5 if mono else 1) / a ** .5 - (4.0 if mono else 0)) for a, b in zip(z, z[1:])])
        s.b = nn.ParameterList([nn.Parameter(torch.randn(b) * 0.5) for b in z[1:]])
    def forward(s, x):
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            x = F.linear(x, F.softplus(W) if s.mono else W, b)
            if i < len(s.W) - 1: x = torch.cat([F.elu(x[:, ::2]), -F.elu(-x[:, 1::2])], 1) if s.mono else F.relu(x)
        return x[:, 0]

def nn_fit(X, y, w, seed, mono=False, epochs=12, bs=4096, cfg=None):
    DEV = "cpu" if len(X) < 20000 else globals()["DEV"]      # very small tables train faster on the CPU
    cfg = cfg or NN_GRID[0]; epochs = epochs * cfg["mult"]
    torch.manual_seed(seed)
    G = (lambda a: np.log1p(100 * np.maximum(a, 0))) if mono else (lambda a: np.sign(a) * np.log1p(np.abs(a)))
    L = G(X); mu, sd = L.mean(0), L.std(0) + 1e-6           # log1p is increasing, so monotonicity is preserved
    T = lambda a: torch.tensor(((G(a) - mu) / sd).astype(np.float32), device=DEV)
    Xt, yt, wt = T(X), torch.tensor(y.astype(np.float32), device=DEV), torch.tensor(w.astype(np.float32), device=DEV)
    m = MLP(X.shape[1], mono, cfg["h"]).to(DEV); o = torch.optim.Adam(m.parameters(), 3e-3); st = len(Xt) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 1e-2, epochs=epochs, steps_per_epoch=st)
    for _ in range(epochs):
        p = torch.randperm(len(Xt), device=DEV)
        for b in range(st):
            i = p[b * bs:(b + 1) * bs]; l = (F.binary_cross_entropy_with_logits(m(Xt[i]), yt[i], reduction="none") * wt[i]).mean()
            o.zero_grad(); l.backward(); o.step(); sch.step()
    def pred(Z):
        with torch.no_grad(): return np.concatenate([m(T(Z[i:i + 65536])).cpu().numpy() for i in range(0, len(Z), 65536)])
    return m, pred

def ae_fit(B, seed, epochs=60, bs=512):
    """Per-device deep autoencoder trained on benign commissioning traffic (N-BaIoT style)."""
    torch.manual_seed(seed); lo, hi = B.min(0), B.max(0); d = B.shape[1]
    T = lambda a: torch.tensor(np.clip((a - lo) / (hi - lo + 1e-9), -10, 10).astype(np.float32), device=DEV)
    h = [int(d * f) for f in (.75, .5, .33, .25)]; z = [d, *h, *h[-2::-1], d]; L = []
    for i, (a, b) in enumerate(zip(z, z[1:])): L += [nn.Linear(a, b)] + ([nn.Tanh()] if i < len(z) - 2 else [])
    m = nn.Sequential(*L).to(DEV); o = torch.optim.Adam(m.parameters(), 1e-3); X = T(B)
    for _ in range(epochs):
        p = torch.randperm(len(X), device=DEV)
        for i in p.split(bs): l = F.mse_loss(m(X[i]), X[i]); o.zero_grad(); l.backward(); o.step()
    def pred(Z):
        with torch.no_grad():
            return np.concatenate([((m(t) - t) ** 2).mean(1).cpu().numpy() for t in (T(Z[i:i + 65536]) for i in range(0, len(Z), 65536))])
    return m, pred

def balanced(y, grp):
    """Sample weights giving every (group, class) cell equal mass, mean 1."""
    k = grp.astype(np.int64) * 2 + y; u, inv, c = np.unique(k, return_inverse=True, return_counts=True)
    w = 1.0 / c[inv]; return w / w.mean()


# ---------------------------------------------------------------- hybrid detector and certifiability bound
def hybrid(fm, fu, th):
    """max of the standardised monotone and unconstrained scores (threshold data th). Whatever the monotone
    member flags on its own stays flagged under any cover traffic, because the maximum cannot fall below it."""
    P = []
    for f in (fm, fu):
        s = f(th); P.append((np.quantile(s, .99, method="higher"), s.std() + 1e-9))
    part = lambda Z, i, f: (f(Z) - P[i][0]) / P[i][1]
    return (lambda Z: np.maximum(part(Z, 0, fm), part(Z, 1, fu))), (lambda Z: part(Z, 0, fm))

def dominated(A, B, chunk=200):
    """For every row of A: share of benign rows in B that dominate it componentwise. A detector that is
    non-decreasing in all columns and flags row a must flag all of them, so this share is a lower bound on its FPR."""
    tol = 1e-9 * (1 + np.abs(A)); return np.concatenate([(B[None] >= (A[i:i + chunk] - tol[i:i + chunk])[:, None]).all(2).mean(1) for i in range(0, len(A), chunk)])
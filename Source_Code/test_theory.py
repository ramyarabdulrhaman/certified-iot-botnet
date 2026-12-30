"""Checks (a) that stream sums recovered from weight/mean/variance merge additively, using
a packet-level re-implementation of damped incremental statistics, and (b) monotonicity."""
import numpy as np
from common import *
r = np.random.default_rng(1)
class Inc:                                             # damped incremental statistic
    def __init__(s, l): s.l, s.w, s.a, s.b, s.t = l, 0., 0., 0., None
    def add(s, t, v):
        f = 1 if s.t is None else 2 ** (-s.l * (t - s.t)); s.w = s.w * f + 1; s.a = s.a * f + v; s.b = s.b * f + v * v; s.t = t
    def at(s, t): f = 2 ** (-s.l * (t - s.t)); return np.array([s.w * f, s.a * f, s.b * f])
err = 0
for _ in range(200):
    l = float(r.choice([5, 3, 1, .1, .01])); n, m = r.integers(5, 200, 2)
    A = np.c_[np.sort(r.uniform(0, 20, n)), r.integers(60, 1515, n)]; C = np.c_[np.sort(r.uniform(0, 20, m)), r.integers(60, 1515, m)]
    M = np.r_[A, C]; M = M[np.argsort(M[:, 0])]; o = []
    for P in (A, C, M):
        s = Inc(l); [s.add(t, v) for t, v in P]; o.append(s.at(20.0))
    err = max(err, np.abs((o[0] + o[1] - o[2]) / o[2]).max())
print("max relative additivity error over 200 random merges:", err); assert err < 1e-9
s = Inc(1.0); [s.add(k / 10, 590.) for k in range(5000)]
print("cbr closed form vs simulation:", cbr(10, 590)[2], s.at(499.9 + 0)); assert np.allclose(cbr(10, 590)[2], s.at(499.9))
X = r.exponential(size=(20000, 60)); y = (X[:, 0] * X[:, 1] - X[:, 2] > .5).astype(int); w = np.ones(len(y))
_, f = xgb_fit(X, y, w, 0, mono=[1] * 60, rounds=60); _, g = nn_fit(X, y, w, 0, mono=True, epochs=4)
Z = X + r.exponential(size=X.shape) * (r.random(X.shape) < .3)
print("min score change, monotone XGB / NN:", (f(Z) - f(X)).min(), (g(Z) - g(X)).min())
from sklearn.metrics import roc_auc_score as auc; print("fit auc", auc(y, f(X)), auc(y, g(X)))
assert (f(Z) - f(X)).min() >= 0 and (g(Z) - g(X)).min() > -1e-4

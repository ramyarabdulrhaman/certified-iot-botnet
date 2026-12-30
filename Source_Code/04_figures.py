"""Step 4. Aggregate all finished runs, write numbers.json / CSV tables and draw the figures."""
import csv, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import RESULTS, FIGS, TABLES

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
                     "axes.axisbelow": True, "axes.edgecolor": "#888888", "legend.frameon": False, "savefig.dpi": 400, "mathtext.fontset": "stix"})
BLUE, ORANGE, AQUA, INK, GREY, VIOLET = "#257de0", "#f47230", "#00b894", "#191919", "#9a9a9a", "#7b4fd0"
ORDER = ["XGB-Full", "XGB-Channel", "XGB-AdvTrain", "MLP-Full", "XGB-Additive", "AE-Benign", "MonoNN", "MonoXGB", "Hybrid", "Hybrid-Adv"]
MODES = ("other", "same", "socket")


def save(f, n):
    for e in ("png", "pdf"): f.savefig(FIGS / f"{n}.{e}", bbox_inches="tight", facecolor="white")
    plt.close(f)


def read(pat): return [json.load(open(p)) for p in sorted(RESULTS.glob(pat))]


N = {}
# ------------------------------------------------------------------ N-BaIoT
M = [j for j in read("nbaiot_main_*_s*.json") if "Hybrid-Adv" in j["models"]]; DEV = sorted({j["device"] for j in M}); N["n_runs"] = len(M)
get = lambda j, n, k: min(j["models"][n][f"tpr_attacked_{m}"] for m in MODES) if k == "tpr_worst" else max(j["models"][n][f"evasion_{m}"] or 0 for m in MODES) if k == "evasion_worst" else \
    j["models"][n]["n_eval_detected"] / j["models"][n]["n_eval"] if k == "tpr_eval" else j["models"][n].get(k)
F = ["auc", "fpr", "tpr", "tpr_at_1pct_testfpr", "tpr_eval", "tpr_attacked_other", "tpr_attacked_same", "tpr_attacked_socket", "tpr_worst", "evasion_worst", "certified_floor", "latency_ms_row", "bytes", "fit_s"]
per = {n: {d: {k: (lambda v: float(np.mean(v)) if v else None)([get(j, n, k) for j in M if j["device"] == d and get(j, n, k) is not None]) for k in F} for d in DEV} for n in ORDER}
col = lambda n, k: np.array([per[n][d][k] for d in DEV if per[n][d][k] is not None], float)
N["nbaiot"] = {n: {k: dict(mean=float(col(n, k).mean()), sd=float(col(n, k).std(ddof=1)) if len(col(n, k)) > 1 else 0., min=float(col(n, k).min()), max=float(col(n, k).max())) for k in F if len(col(n, k))} for n in ORDER}
N["per_device"] = per; N["min_delta"] = {n: float(min(j["models"][n][f"min_delta_{m}"] for j in M for m in MODES)) for n in ORDER}
N["bound"] = {d: float(np.mean([j["bound_all"] for j in M if j["device"] == d])) for d in DEV}
TY = sorted({t for j in M for t in j["bound"]})
N["bound_by_type"] = {t: float(np.mean([j["bound"][t] for j in M if t in j["bound"]])) for t in TY}
N["tpr_by_type"] = {n: {t: float(np.mean([j["models"][n]["tpr_by"][t] for j in M if t in j["bound"]])) for t in TY} for n in ORDER}
N["surv_by_type"] = {n: {t: float(np.mean([(lambda D: min(D[f"evasion_{m}_by_attack"][t][1] - D[f"evasion_{m}_by_attack"][t][0] for m in MODES) / 150)(j["models"][n]) for j in M if t in j["bound"]])) for t in TY} for n in ORDER}
cv = sorted({c for j in M for c in j["models"]["XGB-Full"]["evasion_other_by_cover"]})
N["cover"] = {n: {m: {c: float(np.mean([j["models"][n][f"evasion_{m}_by_cover"].get(c, 0) for j in M])) for c in cv} for m in MODES} for n in ORDER}
with open(TABLES / "nbaiot_per_device.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["detector", "device"] + F); [w.writerow([n, d] + [per[n][d][k] for k in F]) for n in ORDER for d in DEV]
AB = read("nbaiot_abl_*_s0.json"); s0 = [j for j in M if j["seed"] == 0]
if AB:
    N["ablation"] = {n: {k: float(np.mean([get(j, n, k) for j in AB])) for k in ("auc", "fpr", "tpr", "tpr_worst")} for n in AB[0]["models"]}
    N["ablation"]["MonoXGB"] = {k: float(np.mean([get(j, "MonoXGB", k) for j in s0])) for k in ("auc", "fpr", "tpr", "tpr_worst")}; N["ablation_devices"] = len(AB)

# ------------------------------------------------------------------ IoT-23
I = {W: [j for j in read(f"iot23_W{W}_s*.json") if "Hybrid-Adv" in next(iter(j["folds"].values()))] for W in (60, 600)}; SLOW = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]; O2 = [n for n in ORDER if n != "XGB-Channel"]
N["iot"] = {}
for W, L in I.items():
    if not L: continue
    CAP = sorted(L[0]["folds"]); a = lambda n, s, k: np.array([j["folds"][s][n][k] for j in L], float)
    D = {n: {s: {k: a(n, s, k).mean(0).tolist() for k in ("auc", "fpr", "tpr", "tpr_matched", "slow", "slow_cover")} | {"min_delta": float(a(n, s, "min_delta").min()), "sd_cover": float(np.array([j["folds"][s][n]["slow_cover"][0] for j in L]).std(ddof=1)) if len(L) > 1 else 0.} for s in CAP} for n in O2}
    tax = lambda c: next((q for q, v in zip(SLOW, c) if v < .5), None)                       # slowdown at which fewer than half of the windows are detected
    N["iot"][W] = dict(seeds=len(L), n_attack=L[0]["n_attack"], n_benign=L[0]["n_benign"], med_flows=L[0]["med_flows"], bound={s: float(np.mean([j["bound"][s] for j in L])) for s in CAP}, det=D,
                       mean={n: {k: float(np.mean([D[n][s][k] for s in CAP])) for k in ("auc", "fpr", "tpr")} | {"clean": float(np.mean([D[n][s]["slow"][0] for s in CAP])), "cover": float(np.mean([D[n][s]["slow_cover"][0] for s in CAP]))} for n in O2},
                       curve={n: {k: np.mean([D[n][s][k] for s in CAP], 0).tolist() for k in ("slow", "slow_cover")} for n in O2}, tax={n: {s: [tax(D[n][s]["slow"]), tax(D[n][s]["slow_cover"])] for s in CAP} for n in O2})
    with open(TABLES / f"iot23_W{W}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["detector", "capture", "auc", "fpr", "tpr", "tpr_matched"] + [f"slow_{q}" for q in SLOW] + [f"slow_cover_{q}" for q in SLOW])
        [w.writerow([n, s] + [D[n][s][k] for k in ("auc", "fpr", "tpr", "tpr_matched")] + D[n][s]["slow"] + D[n][s]["slow_cover"]) for n in O2 for s in CAP]
json.dump(N, open(RESULTS / "numbers.json", "w"), indent=1)

# ------------------------------------------------------------------ Plot: architecture and threat model
f, ax = plt.subplots(figsize=(7.2, 3.1)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 45)
def box(x, y, w, h, t, fc="#ffffff", ec="#444444", fs=8.4): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1", fc=fc, ec=ec, lw=.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)
def arr(a, b, c="#444444", ls="-"): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1, color=c, ls=ls, shrinkA=0, shrinkB=0))
for x, w, c, e, t in ((.5, 25, "#fef5f0", ORANGE, "Infected IoT device"), (31, 68.5, "#f3f8fe", BLUE, "Gateway detector")): ax.add_patch(FancyBboxPatch((x, 1), w, 43, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec=e, lw=.9)); ax.text(x + 1.5, 40.7, t, fontsize=9.2, weight="bold", color=INK)
box(3, 27, 20, 8.5, "attack traffic\n(may be slowed down)"); box(3, 8, 20, 8.5, "cover traffic to any\nhost, any amount"); ax.text(13, 21.8, "+", ha="center", va="center", fontsize=15, color=INK)
box(34, 14, 17, 17, "per-device streams\n$w,\\ LS,\\ SS$ at five\ndecay rates\n(host, channel,\nsocket, rest)"); arr((23.4, 31), (33.6, 25)); arr((23.4, 12.2), (33.6, 19))
box(56, 27, 18, 9, "monotone detector\n(certified)"); box(56, 8, 18, 9, "unconstrained\ndetector"); arr((51.4, 24.5), (55.6, 30)); arr((51.4, 20.5), (55.6, 14))
box(79, 17.5, 17.5, 10, "maximum of\nstandardised scores\n$>$ threshold?"); arr((74.4, 31), (78.6, 25.5)); arr((74.4, 13), (78.6, 19.5)); ax.text(65, 38, "score cannot fall when cover is added", ha="center", fontsize=8, color=INK); ax.text(65, 4.6, "high clean detection, no guarantee", ha="center", fontsize=8, color=INK)
save(f, "fig1_architecture")

# ------------------------------------------------------------------ Plot: N-BaIoT: detection before and after the adaptive cover attack
f, A = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw=dict(width_ratios=[1.6, 1])); y = np.arange(len(ORDER))[::-1]
a, b = A
for i, n in zip(y, ORDER):
    c0, c1 = 100 * col(n, "tpr_eval").mean(), 100 * col(n, "tpr_worst").mean(); a.plot([c1, c0], [i, i], color="#c9c9c9", lw=3, zorder=1, solid_capstyle="round"); a.scatter(c0, i, s=42, color=INK, zorder=2, label="No cover" if i == y[0] else None); a.scatter(c1, i, s=42, color=ORANGE, marker="D", zorder=3, label="Strongest cover option per row" if i == y[0] else None)
    a.scatter(100 * col(n, "tpr_worst"), np.full(len(DEV), i - .27), s=7, color=ORANGE, alpha=.5, zorder=2, lw=0)
a.set_yticks(y, ORDER); a.set_xlabel("Attack rows detected (%)"); a.set_xlim(-2, 104); a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.45, 1.14), ncol=2, handletextpad=.2); a.grid(axis="y", visible=False)
b.barh(y, [100 * col(n, "fpr").mean() for n in ORDER], .55, color=[BLUE if n in ("MonoXGB", "Hybrid", "Hybrid-Adv", "MonoNN") else GREY for n in ORDER]); b.axvline(1, color=INK, lw=1, ls="--"); b.set_xlabel("False-positive rate (%)"); b.grid(axis="y", visible=False); f.tight_layout(w_pad=1); save(f, "fig2_nbaiot")

# ------------------------------------------------------------------ Plot: by attack type: survival under cover, and the bound
f, a = plt.subplots(figsize=(7.2, 3.3)); a.grid(False); Q = ORDER + ["Certifiable (bound)"]; Z = np.array([[100 * N["surv_by_type"][n][t] for t in TY] for n in ORDER] + [[100 * N["bound_by_type"][t] for t in TY]])
from matplotlib.colors import LinearSegmentedColormap
im = a.imshow(Z, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff", "#86b8f0", "#257de0", "#0b3d78"]), vmin=0, vmax=100, aspect="auto")
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]): a.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if Z[i, j] > 55 else INK)
a.axhline(len(ORDER) - .5, color=INK, lw=1); a.set_yticks(range(len(Q)), Q, fontsize=8.5); a.set_xticks(range(len(TY)), [t.replace("_", "\n") for t in TY], fontsize=8); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
cb = f.colorbar(im, pad=.015); cb.set_label("Rows still detected (%)", fontsize=9); cb.outline.set_visible(False); f.tight_layout(); save(f, "fig3_by_attack")

# ------------------------------------------------------------------ Plot: IoT-23: slowdown with and without cover
if I[60]:
    f, A = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); C = N["iot"][60]["curve"]
    for a, k, t in zip(A, ("slow", "slow_cover"), ("(a) Slowdown only", "(b) Slowdown and strongest cover")):
        for n, c, m, ls in (("XGB-Full", GREY, "s", "-"), ("XGB-AdvTrain", ORANGE, "^", "-"), ("AE-Benign", VIOLET, "P", "-."), ("MonoXGB", BLUE, "o", "-"), ("Hybrid", AQUA, "D", "--"), ("Hybrid-Adv", INK, "v", ":")): a.plot(SLOW, 100 * np.array(C[n][k]), color=c, marker=m, ms=4.5, lw=1.6, ls=ls, label=n)
        a.set_xscale("log"); a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"]); a.set_xlabel("Slowdown factor"); a.set_title(t, loc="left", fontsize=9.5); a.set_ylim(-3, 103)
    A[0].set_ylabel("Attack windows detected (%)"); h, l = A[0].get_legend_handles_labels(); f.tight_layout(rect=(0, 0, 1, .92), w_pad=1); f.legend(h, l, fontsize=8, ncol=6, columnspacing=1.2, loc="upper center"); save(f, "fig4_slowdown")
    CAP = sorted(N["iot"][60]["det"]["MonoXGB"]); f, a = plt.subplots(figsize=(7.2, 2.7)); K = [("XGB-Full", GREY), ("XGB-AdvTrain", ORANGE), ("AE-Benign", VIOLET), ("MonoXGB", BLUE), ("Hybrid", AQUA), ("Hybrid-Adv", INK)]; x = np.arange(len(CAP) + 1)
    for i, (n, c) in enumerate(K):
        v = [100 * N["iot"][60]["det"][n][s]["slow_cover"][0] for s in CAP]; q = [100 * N["iot"][60]["det"][n][s]["slow"][0] for s in CAP]; v.append(np.mean(v)); q.append(np.mean(q)); u = x + (i - 2.5) * .14
        a.bar(u, v, .125, color=c, label=n); a.plot(u, q, "_", color="#c0392b", ms=7, mew=1.5, label="without cover" if i == 0 else None)
    a.set_xticks(x, [s.replace("M", "Capture ") for s in CAP] + ["Mean"]); a.set_ylabel("Windows detected (%)"); a.set_ylim(0, 105); a.grid(axis="x", visible=False); a.legend(fontsize=7.6, ncol=7, loc="upper center", bbox_to_anchor=(.5, 1.18), handlelength=1.1, columnspacing=1); f.tight_layout(); save(f, "fig5_iot_captures")

print("runs", len(M), {k: len(v) for k, v in I.items()}, "ablation", len(AB))
for n in ORDER: print(f"{n:13s}", {k: round(v["mean"], 4) for k, v in N["nbaiot"][n].items() if k not in ("bytes", "fit_s")}, "min delta", round(N["min_delta"][n], 4))
print("bound", N["bound"], N["bound_by_type"])
for W in N["iot"]:
    print("IoT", W, N["iot"][W]["seeds"], N["iot"][W]["bound"])
    for n in O2: print(f"  {n:13s}", {k: round(v, 3) for k, v in N["iot"][W]["mean"][n].items()}, {s: round(N["iot"][W]["det"][n][s]["slow_cover"][0], 2) for s in N["iot"][W]["det"][n]}, "tax", N["iot"][W]["tax"][n])
print("ablation", json.dumps(N.get("ablation")))

"""Additional presentation figures (v3): savings vs PABFD, critical-difference diagram,
runtime scaling, ablation effect sizes, robustness trade-off."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import json, glob, pickle, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyse import load, group_metrics

R = str(RESULTS); RW = str(RAW); FIG = str(FIGURES)
S = json.load(open(f"{R}/summary.json")); X = json.load(open(f"{R}/extra_info.json"))
SC = [100, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]
COL = {"MO-ADE": "#1F4E9C", "MOEA/D": "#D9822B", "NSGA-II": "#3D9970", "MOGWO": "#8E44AD",
       "MODE": "#7F8C8D", "PABFD": "#C0392B", "RK-Random": "#B8B8B8"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.png", dpi=600, bbox_inches="tight"); plt.close(fig)


# ---------------- Fig 7: savings relative to PABFD ----------------
def fig_savings():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    x = np.arange(len(SC))
    for m, mk in (("MO-ADE", "o"), ("MOEA/D", "s"), ("MOGWO", "^"), ("MODE", "D")):
        p = [100 * (S["raw"]["PABFD"][str(N)]["minf1"] - S["raw"][m][str(N)]["minf1"]) / S["raw"]["PABFD"][str(N)]["minf1"] for N in SC]
        q = [100 * (S["raw"]["PABFD"][str(N)]["minf3"] - S["raw"][m][str(N)]["minf3"]) / S["raw"]["PABFD"][str(N)]["minf3"] for N in SC]
        lw = 1.8 if m == "MO-ADE" else 1.0
        axs[0].plot(x, p, marker=mk, ms=3.5, lw=lw, color=COL[m], label=m if m != "MOEA/D" else "MOEA/D-DE")
        axs[1].plot(x, q, marker=mk, ms=3.5, lw=lw, color=COL[m])
    for a, t in zip(axs, ("(a) Power saving vs. PABFD (%)", "(b) Active-server reduction vs. PABFD (%)")):
        a.axhline(0, color="k", lw=0.8); a.set_xticks(x); a.set_xticklabels([f"{N:,}" for N in SC], rotation=45, fontsize=7.5)
        a.set_xlabel("Number of VMs ($N$)"); a.set_title(t, fontsize=9, loc="left")
        a.axhspan(a.get_ylim()[0] if False else -200, 0, color="#C0392B", alpha=0.05, zorder=0)
    axs[0].set_ylim(-70, 28); axs[1].set_ylim(-110, 50)
    axs[0].text(9.2, -66, "below 0: worse than PABFD", ha="right", fontsize=7, color="#C0392B")
    axs[0].annotate("20.6%", (0, 20.6), xytext=(1.2, 24), fontsize=7.5, color=COL["MO-ADE"], arrowprops=dict(arrowstyle="-", lw=0.5, color=COL["MO-ADE"]))
    axs[1].annotate("41%", (0, 40.9), xytext=(1.2, 45), fontsize=7.5, color=COL["MO-ADE"], arrowprops=dict(arrowstyle="-", lw=0.5, color=COL["MO-ADE"]))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); save(fig, "Figure4_savings")


# ---------------- Fig 8: critical-difference diagram ----------------
def fig_cd():
    ranks = S["main_stats"]["pooled_rank"]  # higher is better (6 best)
    names = {"MO-ADE": "MO-ADE", "MOEA/D": "MOEA/D-DE", "NSGA-II": "NSGA-II", "MOGWO": "MOGWO", "MODE": "MODE", "PABFD": "PABFD"}
    k, n = 6, 300
    q05 = 2.850  # Studentised range / sqrt(2), k = 6, alpha = 0.05 (Demsar 2006)
    cd = q05 * np.sqrt(k * (k + 1) / (6 * n))
    r = {m: 7 - v for m, v in ranks.items()}  # convert to 1 = best
    fig, ax = plt.subplots(figsize=(7.0, 2.1)); ax.axis("off"); ax.grid(False)
    ax.set_xlim(0.6, 6.4); ax.set_ylim(-0.75, 1.05)
    ax.plot([1, 6], [0.6, 0.6], color="k", lw=1)
    for t in range(1, 7):
        ax.plot([t, t], [0.6, 0.68], color="k", lw=1); ax.text(t, 0.76, str(t), ha="center", fontsize=8.5)
    for t in np.arange(1.5, 6, 1):
        ax.plot([t, t], [0.6, 0.64], color="k", lw=0.6)
    ax.plot([1, 1 + cd], [0.95, 0.95], color="k", lw=1.5); ax.plot([1, 1], [0.92, 0.98], color="k", lw=1); ax.plot([1 + cd] * 2, [0.92, 0.98], color="k", lw=1)
    ax.text(1 + cd / 2, 1.0, f"CD = {cd:.3f}", ha="center", fontsize=8)
    order = sorted(r, key=lambda m: r[m])
    left = order[:3]; right = order[3:][::-1]
    for i, m in enumerate(left):
        y = 0.25 - 0.42 * i
        ax.plot([r[m], r[m], 0.85], [0.6, y, y], color=COL[m], lw=1.2)
        ax.text(0.8, y, f"{names[m]} ({r[m]:.2f})", ha="right", va="center", fontsize=8.5, color=COL[m], fontweight="bold" if m == "MO-ADE" else None)
    for i, m in enumerate(right):
        y = 0.25 - 0.42 * i
        ax.plot([r[m], r[m], 6.15], [0.6, y, y], color=COL[m], lw=1.2)
        ax.text(6.2, y, f"({r[m]:.2f}) {names[m]}", ha="left", va="center", fontsize=8.5, color=COL[m])
    # cliques: groups not significantly different
    srt = [order[0]] + order[1:]
    cl = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and r[order[j + 1]] - r[order[i]] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for c, (i, j) in enumerate(cl):
        y = 0.45 - 0.08 * c
        ax.plot([r[order[i]] - 0.03, r[order[j]] + 0.03], [y, y], color="k", lw=3, solid_capstyle="round")
    save(fig, "Figure6_cd")
    return cd, r, cl


# ---------------- Fig 9: runtime scaling ----------------
def fig_runtime():
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    NM = np.array([N * 500 for N in SC], float)
    for m, mk in (("MO-ADE", "o"), ("MOEA/D", "s"), ("NSGA-II", "v"), ("MODE", "D"), ("RK-Random", "x")):
        y = [S["runtime"][m][str(N)] for N in SC]
        xs, ys = list(NM), list(y)
        if m in ("MO-ADE", "MOEA/D", "NSGA-II", "MODE"):
            for N, Mh in ((4000, 1000), (8000, 2000)):
                xs.append(N * Mh); ys.append(X[f"large_{N}"]["t"][m])
        lab = {"MOEA/D": "MOEA/D-DE", "RK-Random": "decoder only (RK-Random)"}.get(m, m)
        ax.loglog(xs, ys, marker=mk, ms=3.5, lw=1.6 if m == "MO-ADE" else 0.9, color=COL[m], label=lab)
    xs = np.array(list(NM[-4:]) + [4000 * 1000, 8000 * 2000], float)
    ys = np.array([S["runtime"]["MO-ADE"][str(N)] for N in SC[-4:]] + [X["large_4000"]["t"]["MO-ADE"], X["large_8000"]["t"]["MO-ADE"]])
    sl, ic = np.polyfit(np.log10(xs), np.log10(ys), 1)
    xx = np.logspace(np.log10(xs[0]), np.log10(xs[-1]), 10)
    ax.loglog(xx, 10 ** (ic + sl * np.log10(xx)) * 1.35, "k--", lw=0.8)
    ax.text(xx[3], 10 ** (ic + sl * np.log10(xx[3])) * 2.1, f"slope = {sl:.2f}", fontsize=8, rotation=28)
    ax.set_xlabel(r"Problem size $N \times M$"); ax.set_ylabel("Wall-clock time per run (s)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "Figure10_runtime")
    return sl


# ---------------- Fig 10: ablation effect sizes ----------------
def fig_ablation():
    data = load()
    ABL = ["MO-ADE", "w/o-PA", "w/o-SS", "jDE-PA", "Pareto-acc", "MODE"]
    d = {m: [] for m in ABL[1:]}
    for (N, r), o in data.items():
        h, _, _, _ = group_metrics(o, ABL)
        for m in ABL[1:]:
            d[m].append(h[m] - h["MO-ADE"])
    rng = np.random.default_rng(1)
    lab = {"w/o-PA": "fixed $F$, $CR$\n(w/o-PA)", "w/o-SS": "fixed operator prob.\n(w/o-SS)", "jDE-PA": "jDE adaptation\n(jDE-PA)",
           "Pareto-acc": "parent-only acceptance\n(Pareto-acc)", "MODE": "all removed\n(MODE)"}
    order = ["jDE-PA", "w/o-SS", "w/o-PA", "Pareto-acc", "MODE"]
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    for i, m in enumerate(order):
        v = np.array(d[m]); bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); mu = v.mean()
        c = "#1F4E9C" if mu > 0 else "#C0392B"
        if lo < 0 < hi: c = "#7F8C8D"
        ax.barh(i, mu, color=c, alpha=0.8, height=0.6)
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], color="k", lw=0.8, capsize=2.5)
        ax.text((hi + 0.01) if mu >= 0 else (lo - 0.01), i, f"{mu:+.3f}", va="center", ha="left" if mu >= 0 else "right", fontsize=7.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[m] for m in order], fontsize=7.5)
    ax.set_xlabel("Mean HV difference from MO-ADE (300 instances, 95% bootstrap CI)")
    ax.set_xlim(-0.68, 0.12); ax.invert_yaxis()
    fig.tight_layout(); save(fig, "Figure9_ablation")


# ---------------- Fig 11: robustness trade-off across the front ----------------
def fig_robust():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    out = {}
    for a, N in zip(axs, (200, 1000, 2000)):
        fn = f"{RW}/robfront_N{N}.pkl"
        if not os.path.exists(fn):
            continue
        recs = pickle.load(open(fn, "rb"))
        for m, mk in (("MOEA/D", "s"), ("MO-ADE", "o")):
            xs, ys = [], []
            for rec in recs:
                pp = rec["pabfd"][0][0]
                for f, rb in rec["methods"][m]:
                    xs.append(100 * (f[0] - pp) / pp); ys.append(100 * rb[0])
            a.scatter(xs, ys, s=7 if m == "MO-ADE" else 6, marker=mk, color=COL[m], alpha=0.45 if m == "MO-ADE" else 0.35, edgecolor="none",
                      label="MO-ADE archive" if m == "MO-ADE" else "MOEA/D-DE archive")
            out[(N, m)] = (np.array(xs), np.array(ys))
        px = [0.0] * len(recs); py = [100 * rec["pabfd"][1][0] for rec in recs]
        a.scatter(px, py, marker="*", s=70, color=COL["PABFD"], edgecolor="k", lw=0.4, zorder=5, label="PABFD")
        a.axvline(0, color=COL["PABFD"], lw=0.6, ls=":")
        a.set_title(f"$N = {N:,}$", fontsize=9); a.set_xlabel("Power relative to PABFD (%)")
    axs[0].set_ylabel("Overloaded active hosts (%)\nunder $\\pm$20% demand noise")
    axs[0].legend(fontsize=6.8, frameon=False, loc="upper right", markerscale=1.5)
    fig.tight_layout(); save(fig, "Figure11_robust_tradeoff")
    return out


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["savings", "cd", "runtime", "ablation", "robust"]
    if "savings" in which: fig_savings()
    if "cd" in which: print("cd", fig_cd())
    if "runtime" in which: print("slope", fig_runtime())
    if "ablation" in which: fig_ablation()
    if "robust" in which: fig_robust()

"""Result figures for the revised paper."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = str(RESULTS); RW = str(RAW); FIG = str(FIGURES)
S = json.load(open(f"{R}/summary.json"))
SC = [100, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]
MAIN = ["MO-ADE", "MOEA/D", "NSGA-II", "MOGWO", "MODE", "PABFD"]
COL = {"MO-ADE": "#1f4e9c", "MOEA/D": "#d9822b", "NSGA-II": "#3d9970", "MOGWO": "#8e44ad",
       "MODE": "#7f8c8d", "PABFD": "#c0392b", "RK-Random": "#b8b8b8"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})

# ---- Fig 3: HV bars
fig, ax = plt.subplots(figsize=(9, 3.4))
w = 0.13; x = np.arange(len(SC))
for k, m in enumerate(MAIN):
    y = [S["main_hv"][m][str(N)] for N in SC]; e = [S["main_hv_std"][m][str(N)] for N in SC]
    ax.bar(x + (k - 2.5) * w, y, w, yerr=e, color=COL[m], label=("MOEA/D-DE" if m=="MOEA/D" else m), error_kw=dict(lw=0.6, capsize=1.2))
ax.set_xticks(x); ax.set_xticklabels([f"{N:,}" for N in SC]); ax.set_xlabel("Number of VMs ($N$)")
ax.set_ylabel("Hypervolume"); ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
plt.tight_layout(); plt.savefig(f"{FIG}/Figure3_hvbar.pdf"); plt.savefig(f"{FIG}/Figure3_hvbar.png", dpi=600); plt.close()

# ---- Fig 4: Pareto fronts (one instance, two scales), projections f1-f3 and f1-f2
fig, axs = plt.subplots(2, 2, figsize=(9, 6.2))
for row, N in enumerate((200, 1000)):
    o = pickle.load(open(f"{RW}/grid/uniform_N{N}_r0.pkl", "rb"))
    for m in MAIN:
        F = o["methods"][m]["F"]
        mk = "*" if m == "PABFD" else "o"; sz = 90 if m == "PABFD" else 16
        axs[row, 0].scatter(F[:, 0] / 1000, F[:, 2], s=sz, marker=mk, color=COL[m], label=m, alpha=0.85, edgecolor="none")
        axs[row, 1].scatter(F[:, 0] / 1000, F[:, 1], s=sz, marker=mk, color=COL[m], alpha=0.85, edgecolor="none")
    axs[row, 0].set_ylabel("Active PMs $f_3$"); axs[row, 1].set_ylabel("Imbalance $f_2$")
    for c in range(2):
        axs[row, c].set_xlabel("Power $f_1$ (kW)"); axs[row, c].set_title(f"$N = {N:,}$ VMs, instance 1", fontsize=9)
axs[0, 0].legend(fontsize=7.5, frameon=False, ncol=2)
plt.tight_layout(); plt.savefig(f"{FIG}/Figure5_fronts.pdf"); plt.savefig(f"{FIG}/Figure5_fronts.png", dpi=600); plt.close()

# ---- Fig 5: convergence of archive HV
fig, axs = plt.subplots(1, 3, figsize=(9, 2.9), sharey=False)
ev = np.arange(0, 61, 5) * 40 + 40
for a, N in zip(axs, (200, 1000, 2000)):
    for m in MAIN[:-1]:
        a.plot(ev, S["conv"][str(N)][m], color=COL[m], label=m, lw=1.4)
    a.set_title(f"$N = {N:,}$", fontsize=9); a.set_xlabel("Decoder calls")
axs[0].set_ylabel("Archive hypervolume"); axs[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/Figure7_convergence.pdf"); plt.savefig(f"{FIG}/Figure7_convergence.png", dpi=600); plt.close()

# ---- Fig 6: adaptation dynamics
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
g = np.arange(61)
cm = plt.get_cmap("viridis")
for k, N in enumerate((100, 600, 1200, 2000)):
    t = S["traces"][str(N)]; c = cm(k / 3)
    axs[0].plot(g, t["F"], color=c, label=f"N={N:,}"); axs[1].plot(g, t["CR"], color=c); axs[2].plot(g, t["p1"], color=c)
axs[0].set_title("mean $M_F$", fontsize=9); axs[1].set_title("mean $M_{CR}$", fontsize=9); axs[2].set_title("$p_1$ (DE/rand/1)", fontsize=9)
for a in axs:
    a.set_xlabel("Generation")
axs[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/Figure8_dynamics.pdf"); plt.savefig(f"{FIG}/Figure8_dynamics.png", dpi=600); plt.close()

print("figures written")

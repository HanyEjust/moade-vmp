"""LaTeX tables from summary.json (and extra experiment pickles)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import json, glob, pickle
import numpy as np
from scipy import stats
from analyse import load, group_metrics

R = str(RESULTS)
S = json.load(open(f"{R}/summary.json"))
SC = [100, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]
MAIN = ["MO-ADE", "MOEA/D", "NSGA-II", "MOGWO", "MODE", "PABFD"]
out = {}


def fmt(v, d=4):
    return f"{v:.{d}f}"


# ---- HV table with per-scale marks vs MO-ADE
L = []
for N in SC:
    vals = [S["main_hv"][m][str(N)] for m in MAIN]; best = int(np.argmax(vals))
    cells = []
    for k, m in enumerate(MAIN):
        s = fmt(vals[k]) + "\\,{\\scriptsize(" + fmt(S["main_hv_std"][m][str(N)], 3) + ")}"
        if k == best:
            s = "\\mathbf{" + fmt(vals[k]) + "}\\,{\\scriptsize(" + fmt(S["main_hv_std"][m][str(N)], 3) + ")}"
        mark = "" if m == "MO-ADE" else S["main_stats"][m]["marks"][str(N)]
        mark = {"+": "^{+}", "-": "^{-}", "=": "^{\\approx}", "": ""}[mark]
        cells.append(f"${s}{mark}$")
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(cells) + " \\\\")
means = [np.mean(list(S["main_hv"][m].values())) for m in MAIN]; b = int(np.argmax(means))
L.append("\\midrule")
L.append("\\textbf{Mean} & " + " & ".join(("$\\mathbf{" + fmt(v) + "}$") if k == b else f"${fmt(v)}$" for k, v in enumerate(means)) + " \\\\")
cnt = []
for m in MAIN[1:]:
    mk = list(S["main_stats"][m]["marks"].values())
    cnt.append(f"{mk.count('+')}/{mk.count('=')}/{mk.count('-')}")
L.append("$+/\\approx/-$ & --- & " + " & ".join(cnt) + " \\\\")
out["tab_hv"] = "\n".join(L)

# ---- IGD table
L = []
for N in SC:
    vals = [S["main_igd"][m][str(N)] for m in MAIN]; best = int(np.argmin(vals))
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(("$\\mathbf{" + fmt(v) + "}$") if k == best else f"${fmt(v)}$" for k, v in enumerate(vals)) + " \\\\")
vals = [S["main_igd_mean"][m] for m in MAIN]; best = int(np.argmin(vals))
L.append("\\midrule\n\\textbf{Mean} & " + " & ".join(("$\\mathbf{" + fmt(v) + "}$") if k == best else f"${fmt(v)}$" for k, v in enumerate(vals)) + " \\\\")
out["tab_igd"] = "\n".join(L)

# ---- raw objective table: min power (kW) and min PMs
L = []
for N in SC:
    p = [S["raw"][m][str(N)]["minf1"] / 1000 for m in MAIN]; q = [S["raw"][m][str(N)]["minf3"] for m in MAIN]
    bp, bq = int(np.argmin(p)), int(np.argmin(q))
    cp = [("\\textbf{%.2f}" % v) if k == bp else "%.2f" % v for k, v in enumerate(p)]
    cq = [("\\textbf{%.1f}" % v) if k == bq else "%.1f" % v for k, v in enumerate(q)]
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(cp) + " & " + " & ".join(cq) + " \\\\")
out["tab_raw"] = "\n".join(L)

# ---- f2 range table (min f2 per method) for 4 scales
L = []
for N in SC:
    v = [S["raw"][m][str(N)]["minf2"] for m in MAIN]; b = int(np.argmin(v))
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(("\\textbf{%.1f}" % x) if k == b else "%.1f" % x for k, x in enumerate(v)) + " \\\\")
out["tab_f2"] = "\n".join(L)

# ---- stats table
st = S["main_stats"]
L = []
order = sorted(MAIN, key=lambda m: -st["pooled_rank"][m])
for m in order:
    if m == "MO-ADE":
        L.append(f"\\textbf{{MO-ADE}} & $\\mathbf{{{st['pooled_rank'][m]:.4f}}}$ & ${st['blocked_rank'][m]:.2f}$ & --- & --- & --- & --- & --- \\\\")
        continue
    d = st[m]
    def e(p):
        if p < 1e-3:
            a, b = f"{p:.2e}".split("e")
            return f"${a} \\times 10^{{{int(b)}}}$"
        return f"${p:.4f}$"
    L.append(f"{m} & ${st['pooled_rank'][m]:.4f}$ & ${st['blocked_rank'][m]:.2f}$ & ${d['mean_diff']:+.4f}$ & {d['wins']}/300 & {e(d['p_holm'])} & {d['scale_wins']}/10 & {e(d['pb_holm'])} \\\\")
out["tab_stats"] = "\n".join(L)

# ---- ablation
ABL = ["MO-ADE", "w/o-PA", "w/o-SS", "jDE-PA", "Pareto-acc", "MODE"]
L = []
for N in SC:
    v = [S["abl_hv"][m][str(N)] for m in ABL]; b = int(np.argmax(v))
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(("$\\mathbf{" + fmt(x) + "}$") if k == b else f"${fmt(x)}$" for k, x in enumerate(v)) + " \\\\")
v = [np.mean(list(S["abl_hv"][m].values())) for m in ABL]; b = int(np.argmax(v))
L.append("\\midrule\n\\textbf{Mean} & " + " & ".join(("$\\mathbf{" + fmt(x) + "}$") if k == b else f"${fmt(x)}$" for k, x in enumerate(v)) + " \\\\")
sa = S["abl_stats"]
def e2(p):
    if p < 1e-3:
        a, bb = f"{p:.2e}".split("e"); return f"${a}{{\\times}}10^{{{int(bb)}}}$"
    return f"${p:.3f}$"
L.append("Diff. vs MO-ADE & --- & " + " & ".join(f"${-sa[m]['mean_diff']:+.4f}$" for m in ABL[1:]) + " \\\\")
L.append("Pooled $p$ (Holm) & --- & " + " & ".join(e2(sa[m]["p_holm"]) for m in ABL[1:]) + " \\\\")
out["tab_abl"] = "\n".join(L)

# ---- decoder table
L = []
for N in SC:
    rp = S["repair"][str(N)]
    L.append(f"{N:,}".replace(",", "{,}") + f" & ${S['dec_hv']['MO-ADE'][str(N)]:.4f}$ & ${S['dec_hv']['RK-Random'][str(N)]:.4f}$ & ${S['dec_hv']['PABFD'][str(N)]:.4f}$ & {S['raw_rk'][str(N)]['minf3']:.1f} & {S['raw']['MO-ADE'][str(N)]['minf3']:.1f} & ${rp['frac']:.2f}$ & ${rp['reassigned']:.1f}$ ({100*rp['reassigned']/N:.1f}\\%) \\\\")
out["tab_dec"] = "\n".join(L)

# ---- runtime
RTM = ["MO-ADE", "MOEA/D", "NSGA-II", "MOGWO", "MODE", "RK-Random", "PABFD"]
L = []
for N in SC:
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(f"{S['runtime'][m][str(N)]:.2f}" if m != "PABFD" else f"{1000*np.mean([load_p for load_p in [0]]):.0f}" for m in RTM[:-1]) + " \\\\")
out["tab_rt"] = "\n".join(L)

# ---- robustness table (selected scales)
L = []
for N in (100, 600, 1200, 2000):
    r = S["robust"][str(N)]
    row = [r["MO-ADE|rob_minf1"], r["MO-ADE|rob_minf2"], r["MOEA/D|rob_minf1"], r["NSGA-II|rob_minf1"], r["PABFD|rob_minf1"]]
    L.append(f"{N:,}".replace(",", "{,}") + " & " + " & ".join(f"{100*x[0]:.1f} & {x[1]:.1f}" for x in row) + " \\\\")
out["tab_rob"] = "\n".join(L)

json.dump(out, open(f"{R}/tables.json", "w"), indent=1)
for k, v in out.items():
    print("=====", k); print(v)

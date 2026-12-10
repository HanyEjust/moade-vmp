"""Tables for workload families, decoder-constant sensitivity and larger infrastructures."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import json, glob, pickle, os
import numpy as np
from scipy import stats
from analyse import group_metrics

R = str(RESULTS); RW = str(RAW)
out = json.load(open(f"{R}/tables.json"))
info = {}


def loadd(d, pattern):
    res = {}
    for fn in glob.glob(os.path.join(d, pattern)):
        o = pickle.load(open(fn, "rb")); res[os.path.basename(fn)] = o
    return res


# ---- families
FM = ["MO-ADE", "MOEA/D", "NSGA-II", "MOGWO", "MODE", "PABFD"]
fam = loadd(f"{RW}/families", "*.pkl")
L = []; famstats = {}
for f in ("bimodal", "heavytail"):
    allhv = {m: [] for m in FM}
    for N in (400, 1000, 1800):
        hv = {m: [] for m in FM}
        for k, o in fam.items():
            if o["family"] == f and o["N"] == N:
                h, _, _, _ = group_metrics(o, FM)
                for m in FM:
                    hv[m].append(h[m]); allhv[m].append(h[m])
        v = [np.mean(hv[m]) for m in FM]; b = int(np.argmax(v))
        name = {"bimodal": "Bimodal", "heavytail": "Heavy-tailed"}[f] if N == 400 else ""
        L.append(f"{name} & {N:,}".replace(",", "{,}") + " & " + " & ".join(("$\\mathbf{%.4f}$" % x) if k == b else "$%.4f$" % x for k, x in enumerate(v)) + " \\\\")
        info[f"fam_{f}_{N}"] = dict(zip(FM, v)); info[f"fam_{f}_{N}_n"] = len(hv["MO-ADE"])
    a = np.array(allhv["MO-ADE"]); e = np.array(allhv["MOEA/D"])
    w = stats.wilcoxon(a, e)
    famstats[f] = dict(wins=int((a > e).sum()), n=len(a), p=float(w.pvalue), diff=float((a - e).mean()))
    if f == "bimodal":
        L.append("\\midrule")
out["tab_fam"] = "\n".join(L); info["famstats"] = famstats

# ---- constants
CM = ["MO-ADE", "MOEA/D", "NSGA-II", "MODE", "PABFD"]
labels = [("default", "Default ($a{=}0.1$, $b{=}0.01$, $\\epsilon{=}10^{-6}$)"), ("a0", "$a = 0$"), ("a05", "$a = 0.5$"),
          ("b0", "$b = 0$"), ("b01", "$b = 0.1$"), ("eps3", "$\\epsilon = 10^{-3}$")]
const = loadd(f"{RW}/const", "*.pkl")
grid = {}
for fn in glob.glob(f"{RW}/grid/uniform_N*_r*.pkl"):
    o = pickle.load(open(fn, "rb"))
    if o["N"] in (200, 1000, 2000) and o["r"] < 5:
        grid[os.path.basename(fn)] = o
L = []; sens = {}
for tag, lab in labels:
    row = [lab]
    for N in (200, 1000, 2000):
        hv, rk = [], []
        src = grid if tag == "default" else {k: v for k, v in const.items() if f"_{tag}_N{N}_" in k}
        for k, o in src.items():
            if o["N"] != N:
                continue
            h, _, _, _ = group_metrics(o, CM)
            vals = np.array([h[m] for m in CM])
            hv.append(h["MO-ADE"]); rk.append(stats.rankdata(-vals)[0])
        sens[(tag, N)] = (np.mean(hv) if hv else np.nan, np.mean(rk) if rk else np.nan, len(hv))
        row += ["$%.4f$" % np.mean(hv), "$%.1f$" % np.mean(rk)]
    L.append(" & ".join(row) + " \\\\")
out["tab_sens"] = "\n".join(L)
info["sens"] = {f"{k[0]}_{k[1]}": v for k, v in sens.items()}

# ---- large
LM = ["MO-ADE", "MOEA/D", "NSGA-II", "MODE", "PABFD"]
large = loadd(f"{RW}/large", "*.pkl")
L = []
for N, Mh in ((4000, 1000), (8000, 2000)):
    hv = {m: [] for m in LM}; p = {m: [] for m in LM}; q = {m: [] for m in LM}; t = {m: [] for m in LM}
    for k, o in large.items():
        if o["N"] != N:
            continue
        h, _, _, _ = group_metrics(o, LM)
        for m in LM:
            hv[m].append(h[m]); F = o["methods"][m]["F"]
            p[m].append(F[:, 0].min() / 1000); q[m].append(F[:, 2].min()); t[m].append(o["methods"][m]["time"])
    n = len(hv["MO-ADE"])
    if n == 0:
        continue
    info[f"large_{N}"] = dict(n=n, hv={m: float(np.mean(hv[m])) for m in LM}, p={m: float(np.mean(p[m])) for m in LM},
                             q={m: float(np.mean(q[m])) for m in LM}, t={m: float(np.mean(t[m])) for m in LM})
    lab = f"$({N:,}, {Mh:,})$".replace(",", "{,}")
    for metric, d, fm, best in (("HV", hv, "%.4f", max), ("Min.\\ power (kW)", p, "%.2f", min), ("Min.\\ PMs", q, "%.1f", min), ("Time (s)", t, "%.1f", None)):
        v = [np.mean(d[m]) for m in LM]
        if metric == "Time (s)":
            cells = [fm % x if m != "PABFD" else "%.3f" % x for m, x in zip(LM, v)]
        else:
            b = v.index(best(v)); cells = [("\\textbf{" + fm % x + "}") if k == b else fm % x for k, x in enumerate(v)]
        L.append((lab if metric == "HV" else "") + f" & {metric} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
out["tab_large"] = "\n".join(L[:-1])
json.dump(out, open(f"{R}/tables.json", "w"), indent=1)
json.dump(info, open(f"{R}/extra_info.json", "w"), indent=1, default=float)
print(out["tab_fam"]); print(famstats); print(out["tab_sens"]); print(out["tab_large"])

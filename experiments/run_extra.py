"""Supplementary experiments.
usage: python run_extra.py <exp> <worker_id> <n_workers>
exp in {families, const, large}"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import sys, os
from run_grid import run_instance, SCALES

MAINM = ["MO-ADE", "MODE", "NSGA-II", "MOEA/D", "MOGWO"]
CONST = {"a0": (0.0, 0.01, 1e-6), "a05": (0.5, 0.01, 1e-6), "b0": (0.1, 0.0, 1e-6),
         "b01": (0.1, 0.1, 1e-6), "eps3": (0.1, 0.01, 1e-3)}
R = str(RAW)

exp, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
jobs = []
if exp == "families":
    for fam in ("bimodal", "heavytail"):
        for r in range(10):
            for N in (400, 1000, 1800):
                jobs.append(dict(s_idx=SCALES.index(N), N=N, r=r, family=fam, outdir=f"{R}/families", methods=MAINM))
elif exp == "const":
    for tag, c in CONST.items():
        for r in range(5):
            for N in (200, 1000, 2000):
                jobs.append(dict(s_idx=SCALES.index(N), N=N, r=r, family="uniform", outdir=f"{R}/const",
                                 methods=["MO-ADE", "MODE", "NSGA-II", "MOEA/D"], const=c, tag="_" + tag))
elif exp == "large":
    for r in range(5):
        for N, sf in ((4000, 2), (8000, 4)):
            jobs.append(dict(s_idx=60 + sf, N=N, r=r, family="uniform", outdir=f"{R}/large",
                             methods=["MO-ADE", "MODE", "NSGA-II", "MOEA/D"], scale_factor=sf))
for j, kw in enumerate(jobs):
    if j % nw == wid:
        os.makedirs(kw["outdir"], exist_ok=True)
        run_instance(**kw)
        print("done", exp, kw.get("tag", ""), kw["family"], kw["N"], kw["r"], flush=True)

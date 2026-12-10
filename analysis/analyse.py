"""Load per-instance pickles and compute HV / IGD with per-instance min-max
normalisation over the methods in a comparison group."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import glob, pickle, os
import numpy as np
from pareto import hv3d, igd, nd_mask, normalise

MAIN = ["MO-ADE", "MODE", "NSGA-II", "MOEA/D", "MOGWO", "PABFD"]
ABL = ["MO-ADE", "MO-ADE-noPA", "MO-ADE-noSS", "MO-ADE-SHADE", "MODE"]
DEC = ["MO-ADE", "NSGA-II", "RK-Random", "PABFD"]


def load(family="uniform", d=str(RAW / "grid"), tag=""):
    out = {}
    for fn in glob.glob(os.path.join(d, f"{family}{tag}_N*_r*.pkl")):
        with open(fn, "rb") as fh:
            o = pickle.load(fh)
        out[(o["N"], o["r"])] = o
    return out


def group_metrics(o, group):
    fronts = {m: o["methods"][m]["F"] for m in group}
    nf, lo, span = normalise(fronts)
    U = np.vstack(list(nf.values())); ref = U[nd_mask(U)]
    hv = {m: hv3d(nf[m]) for m in group}
    ig = {m: igd(nf[m], ref) for m in group}
    return hv, ig, lo, span


def hist_hv(o, group, lo, span):
    """Archive HV per snapshot, normalised with the final-instance extrema."""
    out = {}
    for m in group:
        if "hist" not in o["methods"][m]:
            continue
        out[m] = [hv3d(np.clip((F - lo) / span, -1, 10)) for F in o["methods"][m]["hist"]]
    return out


if __name__ == "__main__":
    data = load()
    for N in sorted({k[0] for k in data}):
        hvs = {m: [] for m in MAIN}
        for (n, r), o in data.items():
            if n != N:
                continue
            hv, ig, _, _ = group_metrics(o, MAIN)
            for m in MAIN:
                hvs[m].append(hv[m])
        print(N, {m: round(np.mean(v), 4) for m, v in hvs.items()})
        hvs = {m: [] for m in ABL}
        for (n, r), o in data.items():
            if n == N:
                hv, _, _, _ = group_metrics(o, ABL)
                for m in ABL: hvs[m].append(hv[m])
        print('  abl', {m: round(np.mean(v), 4) for m, v in hvs.items()})
        hvs = {m: [] for m in DEC}
        for (n, r), o in data.items():
            if n == N:
                hv, _, _, _ = group_metrics(o, DEC)
                for m in DEC: hvs[m].append(hv[m])
        print('  dec', {m: round(np.mean(v), 4) for m, v in hvs.items()})
        for (n, r), o in data.items():
            if n == N:
                print('  ', r, {m: (o['methods'][m]['F'].min(0).round(1).tolist(), len(o['methods'][m]['F'])) for m in MAIN})

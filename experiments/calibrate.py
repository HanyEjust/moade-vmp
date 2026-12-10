"""Calibration of MO-ADE settings on instances that are NOT used in the evaluation
(seeds 50000 + N + r, N in {200, 1000, 1800}, r in 0..3).
usage: python experiments/calibrate.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from vmp import make_instance, Evaluator
from pareto import hv3d, normalise
import algos

CFG = {
    "MO-ADE (success-history, T=10)": lambda e, r: algos.moade2(e, r),
    "MO-ADE (jDE, T=10)": lambda e, r: algos.moade2(e, r, param="jde"),
    "MO-ADE (success-history, T=20)": lambda e, r: algos.moade2(e, r, T=20),
    "MOEA/D-DE": algos.moead,
}
if __name__ == "__main__":
    for N in (200, 1000, 1800):
        for r in range(4):
            inst = make_instance(N, 50000 + N + r)
            fr = {k: f(Evaluator(inst), np.random.default_rng([r, len(k)]))["F"] for k, f in CFG.items()}
            nf, _, _ = normalise(fr)
            print(N, r, {k: round(hv3d(v), 3) for k, v in nf.items()}, flush=True)

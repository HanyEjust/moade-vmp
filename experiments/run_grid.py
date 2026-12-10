"""Main benchmark: 10 scales x 30 instances, all methods, one pickle per instance.
usage: python run_grid.py <worker_id> <n_workers> [family] [runs] [scales...]"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import sys, os, pickle, time
import numpy as np
from vmp import make_instance, Evaluator, pabfd, objectives_from_assign, DEFAULT_CONST
from robust import perturb_eval, make_factors
import algos

SCALES = [100, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]
METHODS = {
    "MO-ADE":        lambda ev, r: algos.moade2(ev, r),
    "MODE":          lambda ev, r: algos.moade(ev, r, param="fixed", strat="rand1"),
    "NSGA-II":       algos.nsga2,
    "MOEA/D":        algos.moead,
    "MOGWO":         algos.mogwo,
    "RK-Random":     algos.random_search,
    "w/o-PA":        lambda ev, r: algos.moade2(ev, r, param="fixed"),
    "w/o-SS":        lambda ev, r: algos.moade2(ev, r, strat="fixed"),
    "jDE-PA":        lambda ev, r: algos.moade2(ev, r, param="jde"),
    "Pareto-acc":    lambda ev, r: algos.moade2(ev, r, accept="pareto"),
}
MAIN_METHODS = ["MO-ADE", "MODE", "NSGA-II", "MOEA/D", "MOGWO"]
MID = {k: i for i, k in enumerate(METHODS)}


def run_instance(s_idx, N, r, family, outdir, methods=None, const=DEFAULT_CONST, tag="", scale_factor=1):
    fn = os.path.join(outdir, f"{family}{tag}_N{N}_r{r}.pkl")
    if os.path.exists(fn):
        return
    seed = 1000 * s_idx + r
    inst = make_instance(N, seed, family=family, scale_factor=scale_factor)
    fac = make_factors(N, seed + 7)
    out = dict(N=N, r=r, seed=seed, family=family, methods={})
    a = np.empty(N, np.int64)
    t0 = time.perf_counter(); pabfd(inst["C"], inst["R"], inst["Pi"], inst["Pm"], inst["dc"], inst["dr"], a)
    tp = time.perf_counter() - t0
    f = np.array(objectives_from_assign(a, inst["C"], inst["R"], inst["Pi"], inst["Pm"], inst["dc"], inst["dr"], const[2]))
    rob = perturb_eval(a, inst["dc"], inst["C"], fac)
    out["methods"]["PABFD"] = dict(F=f[None, :], time=tp, rob_minf1=rob, rob_minf2=rob)
    for name in (methods or METHODS):
        ev = Evaluator(inst, const)
        rng = np.random.default_rng([seed, MID[name], 77])
        res = METHODS[name](ev, rng)
        # robustness of two representative members: min power and min imbalance
        for key, col in (("rob_minf1", 0), ("rob_minf2", 1)):
            k = int(np.argmin(res["F"][:, col]))
            _, asg = ev(res["X"][k], keep_assign=True)
            res[key] = perturb_eval(asg, inst["dc"], inst["C"], fac)
        res.pop("X")
        out["methods"][name] = res
    with open(fn, "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    family = sys.argv[3] if len(sys.argv) > 3 else "uniform"
    runs = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    scales = [int(x) for x in sys.argv[5:]] or SCALES
    outdir = str(RAW / "grid")
    os.makedirs(outdir, exist_ok=True)
    jobs = [(SCALES.index(N) if N in SCALES else 50 + N, N, r) for r in range(runs) for N in scales]
    for j, (s, N, r) in enumerate(jobs):
        if j % nw == wid:
            run_instance(s, N, r, family, outdir)
            print(f"done {family} N={N} r={r}", flush=True)

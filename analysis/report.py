"""Compute every table/figure number used in the revised paper -> results/summary.json + figures."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import json, glob, pickle, os, time
import numpy as np
from scipy import stats
from analyse import load, group_metrics, hist_hv
from pareto import hv3d, nd_mask, normalise
from vmp import make_instance, Evaluator

R = str(RESULTS); FIG = str(FIGURES)
SCALES = [100, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2000]
MAIN = ["MO-ADE", "MOEA/D", "NSGA-II", "MOGWO", "MODE", "PABFD"]
ABL = ["MO-ADE", "w/o-PA", "w/o-SS", "jDE-PA", "Pareto-acc", "MODE"]
DEC = ["MO-ADE", "RK-Random", "PABFD"]
S = {}


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj.tolist()


def per_group(data, group, scales):
    hv = {m: {N: [] for N in scales} for m in group}
    ig = {m: {N: [] for N in scales} for m in group}
    for N in scales:
        for r in range(100):
            o = data.get((N, r))
            if o is None:
                continue
            h, i, _, _ = group_metrics(o, group)
            for m in group:
                hv[m][N].append(h[m]); ig[m][N].append(i[m])
    return hv, ig


def stats_block(hv, group, ref="MO-ADE"):
    scales = sorted(next(iter(hv.values())).keys())
    M = np.array([[v for N in scales for v in hv[m][N]] for m in group])  # methods x instances
    out = {}
    fr = stats.friedmanchisquare(*M)
    ranks = np.mean(stats.rankdata(M, axis=0), axis=1)  # higher HV -> higher rank
    out["pooled_friedman"] = (float(fr.statistic), float(fr.pvalue))
    out["pooled_rank"] = dict(zip(group, ranks.round(4).tolist()))
    Mb = np.array([[np.mean(hv[m][N]) for N in scales] for m in group])
    frb = stats.friedmanchisquare(*Mb)
    out["blocked_friedman"] = (float(frb.statistic), float(frb.pvalue))
    out["blocked_rank"] = dict(zip(group, np.mean(stats.rankdata(Mb, axis=0), axis=1).round(3).tolist()))
    iref = group.index(ref)
    comp = [m for m in group if m != ref]
    pp, pb = [], []
    for m in comp:
        j = group.index(m)
        d = M[iref] - M[j]
        w = stats.wilcoxon(M[iref], M[j], method="approx")
        wb = stats.wilcoxon(Mb[iref], Mb[j], method="exact")
        out[m] = dict(n=len(d), wins=int((d > 0).sum()), ties=int((d == 0).sum()), mean_diff=float(d.mean()),
                      W=float(w.statistic), p=float(w.pvalue), Wb=float(wb.statistic), pb=float(wb.pvalue),
                      scale_wins=int((Mb[iref] > Mb[j]).sum()))
        pp.append(w.pvalue); pb.append(wb.pvalue)
    for m, a, b in zip(comp, holm(pp), holm(pb)):
        out[m]["p_holm"] = a; out[m]["pb_holm"] = b
    # per-scale paired tests (30 pairs) for +/=/- marks
    for m in comp:
        marks = {}
        for N in scales:
            a, b = np.array(hv[ref][N]), np.array(hv[m][N])
            if np.allclose(a, b):
                marks[N] = "="; continue
            p = stats.wilcoxon(a, b, method="approx").pvalue
            marks[N] = "=" if p >= 0.05 else ("+" if a.mean() > b.mean() else "-")
        out[m]["marks"] = marks
    return out


def mean_tab(d):
    return {m: {str(N): float(np.mean(v)) for N, v in dd.items()} for m, dd in d.items()}


def std_tab(d):
    return {m: {str(N): float(np.std(v, ddof=1)) for N, v in dd.items()} for m, dd in d.items()}


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    data = load()
    print("instances:", len(data))
    # ---------- main comparison
    hv, ig = per_group(data, MAIN, SCALES)
    S["main_hv"] = mean_tab(hv); S["main_hv_std"] = std_tab(hv); S["main_igd"] = mean_tab(ig)
    S["main_stats"] = stats_block(hv, MAIN)
    ig_stats = {m: float(np.mean([v for N in SCALES for v in ig[m][N]])) for m in MAIN}
    S["main_igd_mean"] = ig_stats
    # ---------- raw objectives (front extremes) + archive sizes + runtime + repair
    raw = {m: {} for m in MAIN}; size = {m: {} for m in MAIN}; rt = {m: {} for m in MAIN + ["RK-Random"]}
    rep = {}
    for N in SCALES:
        for m in MAIN:
            F = [data[(N, r)]["methods"][m]["F"] for r in range(30) if (N, r) in data]
            raw[m][str(N)] = dict(minf1=float(np.mean([f[:, 0].min() for f in F])),
                                  minf2=float(np.mean([f[:, 1].min() for f in F])),
                                  minf3=float(np.mean([f[:, 2].min() for f in F])),
                                  maxf2=float(np.mean([f[:, 1].max() for f in F])))
            size[m][str(N)] = float(np.mean([len(f) for f in F]))
        for m in MAIN + ["RK-Random"]:
            rt[m][str(N)] = float(np.mean([data[(N, r)]["methods"][m]["time"] for r in range(30) if (N, r) in data]))
        o = [data[(N, r)]["methods"]["MO-ADE"] for r in range(30) if (N, r) in data]
        rep[str(N)] = dict(frac=float(np.mean([x["frac_repaired"] for x in o])) * 100,
                           reassigned=float(np.mean([x["mean_reassigned"] for x in o])),
                           unplaced=int(np.sum([x["unplaced"] for x in o])),
                           sec_per_gen=float(np.mean([x["time"] for x in o])) / 61)
    S["raw"] = raw; S["front_size"] = size; S["runtime"] = rt; S["repair"] = rep
    S["unplaced_total"] = int(sum(data[k]["methods"][m].get("unplaced", 0) for k in data for m in data[k]["methods"] if m != "PABFD"))
    # pure decoder cost per call (ms), measured separately
    dec_ms = {}
    for N in SCALES:
        inst = make_instance(N, 1000 * SCALES.index(N)); ev = Evaluator(inst); rng = np.random.default_rng(0)
        X = rng.random((200, 2 * N)); ev(X[0]); t = time.perf_counter()
        for x in X:
            ev(x)
        dec_ms[str(N)] = (time.perf_counter() - t) / 200 * 1000
    S["decoder_ms"] = dec_ms
    # ---------- robustness
    rob = {}
    for N in SCALES:
        rob[str(N)] = {}
        for m in MAIN:
            for key in ("rob_minf1", "rob_minf2"):
                v = np.array([data[(N, r)]["methods"][m][key] for r in range(30) if (N, r) in data])
                rob[str(N)][f"{m}|{key}"] = v.mean(0).tolist()
    S["robust"] = rob
    # ---------- ablation and decoder influence
    hva, _ = per_group(data, ABL, SCALES)
    S["abl_hv"] = mean_tab(hva); S["abl_stats"] = stats_block(hva, ABL)
    hvd, _ = per_group(data, DEC, SCALES)
    S["dec_hv"] = mean_tab(hvd); S["dec_stats"] = stats_block(hvd, DEC)
    rawrk = {}
    for N in SCALES:
        F = [data[(N, r)]["methods"]["RK-Random"]["F"] for r in range(30) if (N, r) in data]
        rawrk[str(N)] = dict(minf1=float(np.mean([f[:, 0].min() for f in F])), minf3=float(np.mean([f[:, 2].min() for f in F])))
    S["raw_rk"] = rawrk
    # ---------- adaptation traces
    tr = {}
    for N in SCALES:
        o = [data[(N, r)]["methods"]["MO-ADE"] for r in range(30) if (N, r) in data]
        tr[str(N)] = dict(p1=np.mean([x["p_trace"][:, 0] for x in o], 0).tolist(),
                          F=np.mean([x["F_trace"] for x in o], 0).tolist(),
                          CR=np.mean([x["CR_trace"] for x in o], 0).tolist())
    S["traces"] = tr
    # ---------- convergence (archive HV per snapshot, MAIN normalisation)
    conv = {}
    for N in SCALES:
        acc = {m: [] for m in MAIN if m != "PABFD"}
        for r in range(30):
            o = data.get((N, r))
            if o is None:
                continue
            _, _, lo, span = group_metrics(o, MAIN)
            h = hist_hv(o, [m for m in MAIN if m != "PABFD"], lo, span)
            for m in acc:
                acc[m].append(h[m])
        conv[str(N)] = {m: np.mean(v, 0).tolist() for m, v in acc.items()}
    S["conv"] = conv
    json.dump(S, open(f"{R}/summary.json", "w"), indent=1)
    print("main hv:", {m: round(np.mean(list(S["main_hv"][m].values())), 4) for m in MAIN})

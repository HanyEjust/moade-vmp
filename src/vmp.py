"""Instance generator, feasibility-preserving decoder, objectives and PABFD
for the tri-objective VM placement benchmark (MO-ADE study)."""
import numpy as np
from numba import njit

# Server classes: units, CPU (MIPS), RAM (GB), P_idle (W), P_max (W)
CLASSES = [(200, 1860.0, 8.0, 117.0, 250.0),
           (200, 2660.0, 16.0, 135.0, 300.0),
           (100, 3200.0, 32.0, 160.0, 380.0)]

DEFAULT_CONST = (0.1, 0.01, 1e-6)  # repair tie-break a, idle-tier b, epsilon in f2
PENALTY = 1e6


def make_hosts(scale_factor=1):
    C, R, Pi, Pm = [], [], [], []
    for (u, c, r, pi, pm) in CLASSES:
        C += [c] * (u * scale_factor); R += [r] * (u * scale_factor)
        Pi += [pi] * (u * scale_factor); Pm += [pm] * (u * scale_factor)
    return (np.array(C), np.array(R), np.array(Pi), np.array(Pm))


def make_instance(N, seed, family="uniform", scale_factor=1):
    """One instance: fresh demand vector and fresh server ordering."""
    rng = np.random.default_rng(seed)
    C, R, Pi, Pm = make_hosts(scale_factor)
    perm = rng.permutation(len(C))
    C, R, Pi, Pm = C[perm], R[perm], Pi[perm], Pm[perm]
    if family == "uniform":
        dc = rng.integers(200, 851, N).astype(np.float64)
        dr = rng.integers(1, 5, N).astype(np.float64)
    elif family == "bimodal":
        # half CPU-intensive, half memory-intensive VMs (same mean CPU 525 MIPS)
        cpu_heavy = rng.random(N) < 0.5
        dc = np.where(cpu_heavy, rng.integers(650, 851, N), rng.integers(200, 401, N)).astype(np.float64)
        dr = np.where(cpu_heavy, rng.integers(1, 2, N), rng.integers(3, 5, N)).astype(np.float64)
        dc = np.round(dc * 525.0 / dc.mean())
    elif family == "heavytail":
        # log-normal demands, clipped to the same ranges, rescaled to mean 525 MIPS / 2.5 GB
        dc = rng.lognormal(0.0, 0.6, N); dc = 200 + (850 - 200) * np.clip(dc / np.quantile(dc, 0.99), 0, 1)
        dc = np.clip(np.round(dc * 525.0 / dc.mean()), 200, 850)
        dr = rng.lognormal(0.0, 0.6, N); dr = 1 + 3 * np.clip(dr / np.quantile(dr, 0.99), 0, 1)
        dr = np.clip(np.round(dr * 2.5 / dr.mean()), 1, 4)
    else:
        raise ValueError(family)
    return dict(C=C, R=R, Pi=Pi, Pm=Pm, dc=dc, dr=dr, N=N, M=len(C))


@njit(cache=True)
def decode(x, C, R, Pi, Pm, dc, dr, a, b, eps, assign):
    """Feasibility-preserving decoder (Algorithm 1). Returns f1,f2,f3,n_repaired,n_unplaced."""
    N = dc.shape[0]; M = C.shape[0]
    order = np.argsort(x[:N])
    sc = C.copy(); sr = R.copy()
    y = np.zeros(M, np.int8)
    act = np.empty(M, np.int64); na = 0
    nrep = 0; nun = 0
    for k in range(N):
        v = order[k]
        h = int(np.ceil(M * x[N + v])) - 1
        if h < 0:
            h = 0
        if h > M - 1:
            h = M - 1
        if not (sc[h] >= dc[v] and sr[h] >= dr[v]):
            nrep += 1
            best = -1; bs = 1e300
            for t in range(na):
                j = act[t]
                if sc[j] >= dc[v] and sr[j] >= dr[v]:
                    rc = (sc[j] - dc[v]) / C[j]; rr = (sr[j] - dr[v]) / R[j]
                    s = abs(rc - rr) + a * rc
                    if s < bs:
                        bs = s; best = j
            if best < 0:
                for j in range(M):
                    if y[j] == 0 and sc[j] >= dc[v] and sr[j] >= dr[v]:
                        s = Pi[j] + b * (C[j] - dc[v])
                        if s < bs:
                            bs = s; best = j
            if best < 0:
                nun += 1; assign[v] = -1
                continue
            h = best
        sc[h] -= dc[v]; sr[h] -= dr[v]
        if y[h] == 0:
            y[h] = 1; act[na] = h; na += 1
        assign[v] = h
    f1 = 0.0; f2 = 0.0; f3 = 0.0
    for t in range(na):
        j = act[t]
        u = (C[j] - sc[j]) / C[j]
        f1 += Pi[j] + (Pm[j] - Pi[j]) * u
        s1 = sc[j] / C[j]; s2 = sr[j] / R[j]
        f2 += (abs(s1 - s2) + eps) / (s1 + s2 + eps)
        f3 += 1.0
    f1 += 1e6 * nun; f2 += 1e6 * nun; f3 += nun
    return f1, f2, f3, nrep, nun


@njit(cache=True)
def objectives_from_assign(assign, C, R, Pi, Pm, dc, dr, eps):
    M = C.shape[0]
    sc = C.copy(); sr = R.copy(); y = np.zeros(M, np.int8)
    for v in range(assign.shape[0]):
        h = assign[v]
        sc[h] -= dc[v]; sr[h] -= dr[v]; y[h] = 1
    f1 = 0.0; f2 = 0.0; f3 = 0.0
    for j in range(M):
        if y[j] == 1:
            u = (C[j] - sc[j]) / C[j]
            f1 += Pi[j] + (Pm[j] - Pi[j]) * u
            s1 = sc[j] / C[j]; s2 = sr[j] / R[j]
            f2 += (abs(s1 - s2) + eps) / (s1 + s2 + eps)
            f3 += 1.0
    return f1, f2, f3


@njit(cache=True)
def pabfd(C, R, Pi, Pm, dc, dr, assign):
    """Power-Aware Best-Fit Decreasing: VMs by decreasing CPU demand, each to the
    host (active or not) with the smallest power increase that fits CPU and RAM."""
    N = dc.shape[0]; M = C.shape[0]
    order = np.argsort(-dc)
    sc = C.copy(); sr = R.copy(); y = np.zeros(M, np.int8)
    for k in range(N):
        v = order[k]; best = -1; bp = 1e300
        for j in range(M):
            if sc[j] >= dc[v] and sr[j] >= dr[v]:
                inc = (Pm[j] - Pi[j]) * dc[v] / C[j]
                if y[j] == 0:
                    inc += Pi[j]
                if inc < bp:
                    bp = inc; best = j
        assign[v] = best
        if best >= 0:
            sc[best] -= dc[v]; sr[best] -= dr[v]; y[best] = 1
    return assign


class Evaluator:
    def __init__(self, inst, const=DEFAULT_CONST):
        self.inst = inst; self.a, self.b, self.eps = const
        self.N = inst["N"]; self.M = inst["M"]; self.D = 2 * self.N
        self.nevals = 0; self.n_repaired_solutions = 0; self.sum_reassigned = 0; self.n_unplaced = 0
        self.buf = np.empty(self.N, np.int64)

    def __call__(self, x, keep_assign=False):
        i = self.inst
        f1, f2, f3, nrep, nun = decode(x, i["C"], i["R"], i["Pi"], i["Pm"], i["dc"], i["dr"],
                                       self.a, self.b, self.eps, self.buf)
        self.nevals += 1
        self.n_repaired_solutions += (nrep > 0); self.sum_reassigned += nrep; self.n_unplaced += nun
        if keep_assign:
            return np.array([f1, f2, f3]), self.buf.copy()
        return np.array([f1, f2, f3])

    def batch(self, X):
        return np.array([self(x) for x in X])

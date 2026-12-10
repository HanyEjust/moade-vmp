"""MO-ADE (moade2), its ablation variants, MODE (moade with fixed settings), NSGA-II,
MOEA/D-DE, MOGWO and random-key search.
All population methods: NP=40, G=60 (2,440 decoder calls incl. initial population),
the same 2N random-key encoding, the same decoder and an external archive of 50."""
import time
import numpy as np
from pareto import archive_update, crowding, nondominated_sort, nd_mask, dominates

NP, G, NARCH = 40, 60, 50
SNAP_EVERY = 5


def _result(AX, AF, hist, t0, ev):
    return dict(X=AX, F=AF, hist=hist, time=time.perf_counter() - t0,
                nevals=ev.nevals, frac_repaired=ev.n_repaired_solutions / ev.nevals,
                mean_reassigned=ev.sum_reassigned / ev.nevals, unplaced=ev.n_unplaced)


# ---------------------------------------------------------------- DE family (parent-only acceptance)
def moade(ev, rng, param="jde", strat="adaptive", F_fix=0.5, CR_fix=0.5,
          tau=0.1, p_best=0.2, p_min=0.1, H=5, Frange=(0.2, 0.9), CRrange=(0.1, 0.9),
          neutral_credit=0.5):
    """param: 'jde' (MO-ADE), 'fixed' (MODE / ablation), 'shade' (success-history)
    strat: 'adaptive' (MO-ADE), 'fixed' (0.5/0.5, no adaptation), 'rand1' (MODE)."""
    t0 = time.perf_counter()
    D = ev.D
    X = rng.random((NP, D)); FX = ev.batch(X)
    Fi = rng.uniform(*Frange, NP); CRi = rng.uniform(*CRrange, NP)
    MF = np.full(H, 0.5); MCR = np.full(H, 0.5); hk = 0
    AX, AF = archive_update(None, None, X, FX, NARCH)
    p = np.array([0.5, 0.5])
    hist = [AF.copy()]
    strat_trace = [p.copy()]; F_trace = [Fi.mean()]; CR_trace = [CRi.mean()]
    for g in range(1, G + 1):
        # --- control parameters for this generation's trials
        if param == "jde":
            Fn = np.where(rng.random(NP) < tau, rng.uniform(*Frange, NP), Fi)
            CRn = np.where(rng.random(NP) < tau, rng.uniform(*CRrange, NP), CRi)
        elif param == "fixed":
            Fn = np.full(NP, F_fix); CRn = np.full(NP, CR_fix)
        else:  # shade
            r = rng.integers(0, H, NP)
            Fn = np.empty(NP)
            for i in range(NP):
                f = -1.0
                while f <= 0:
                    f = MF[r[i]] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                Fn[i] = min(f, 1.0)
            CRn = np.clip(rng.normal(MCR[r], 0.1), 0.0, 1.0)
        # --- strategy draw
        if strat == "rand1":
            use1 = np.ones(NP, bool)
        else:
            use1 = rng.random(NP) < p[0]
        # pbest pool: leading ceil(p|A|) archive members by decreasing crowding distance
        cd = crowding(AF); pool = np.argsort(-cd, kind="stable")[:max(1, int(np.ceil(p_best * len(AF))))]
        n = np.zeros(2); s = np.zeros(2)
        sF, sCR, sw = [], [], []
        for i in range(NP):
            idx = rng.choice(np.delete(np.arange(NP), i), 3, replace=False)
            if use1[i]:
                v = X[idx[0]] + Fn[i] * (X[idx[1]] - X[idx[2]])
            else:
                xb = AX[pool[rng.integers(len(pool))]]
                v = X[i] + Fn[i] * (xb - X[i]) + Fn[i] * (X[idx[0]] - X[idx[1]])
            np.clip(v, 0.0, 1.0, out=v)
            mask = rng.random(D) <= CRn[i]; mask[rng.integers(D)] = True
            u = np.where(mask, v, X[i])
            fu = ev(u)
            k = 0 if use1[i] else 1
            n[k] += 1
            if dominates(fu, FX[i]):
                acc, w = True, 1.0
            elif dominates(FX[i], fu):
                acc, w = False, 0.0
            elif rng.random() < 0.5 and not np.array_equal(fu, FX[i]):
                acc, w = True, neutral_credit
            else:
                acc, w = False, 0.0
            if acc:
                X[i] = u; FX[i] = fu; Fi[i] = Fn[i]; CRi[i] = CRn[i]
                s[k] += w
                if w > 0:
                    sF.append(Fn[i]); sCR.append(CRn[i]); sw.append(w)
        if strat == "adaptive":
            q = np.divide(s, n, out=np.zeros(2), where=n > 0)
            if q.sum() > 0:
                pt = p_min + (1 - 2 * p_min) * q / q.sum()
                p = pt / pt.sum()
        if param == "shade" and sF:
            w = np.array(sw) / np.sum(sw); fF = np.array(sF); fC = np.array(sCR)
            MF[hk] = np.sum(w * fF ** 2) / np.sum(w * fF); MCR[hk] = np.sum(w * fC); hk = (hk + 1) % H
        AX, AF = archive_update(AX, AF, X, FX, NARCH)
        if g % SNAP_EVERY == 0:
            hist.append(AF.copy())
        strat_trace.append(p.copy()); F_trace.append(Fi.mean()); CR_trace.append(CRi.mean())
    res = _result(AX, AF, hist, t0, ev)
    res.update(p_trace=np.array(strat_trace), F_trace=np.array(F_trace), CR_trace=np.array(CR_trace))
    return res


# ---------------------------------------------------------------- NSGA-II
def _sbx(p1, p2, rng, eta=20.0, pc=0.9):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > pc:
        return c1, c2
    D = len(p1)
    m = rng.random(D) < 0.5
    u = rng.random(D)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    a = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2); b = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    c1[m] = a[m]; c2[m] = b[m]
    return np.clip(c1, 0, 1), np.clip(c2, 0, 1)


def _pm(x, rng, eta=20.0, pm=None):
    D = len(x); pm = 1.0 / D if pm is None else pm
    m = rng.random(D) < pm
    if not m.any():
        return x
    u = rng.random(m.sum()); y = x[m]
    d1 = y; d2 = 1 - y
    dq = np.where(u < 0.5,
                  (2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)) ** (1 / (eta + 1)) - 1,
                  1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)) ** (1 / (eta + 1)))
    x = x.copy(); x[m] = np.clip(y + dq, 0, 1)
    return x


def _rank_crowd(F):
    rank = nondominated_sort(F)
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.where(rank == r)[0]; cd[idx] = crowding(F[idx])
    return rank, cd


def nsga2(ev, rng):
    t0 = time.perf_counter()
    D = ev.D
    X = rng.random((NP, D)); FX = ev.batch(X)
    AX, AF = archive_update(None, None, X, FX, NARCH)
    hist = [AF.copy()]
    rank, cd = _rank_crowd(FX)
    for g in range(1, G + 1):
        def tour():
            a, b = rng.integers(NP, size=2)
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            return a if cd[a] > cd[b] else b
        OX = []
        while len(OX) < NP:
            c1, c2 = _sbx(X[tour()], X[tour()], rng)
            OX += [_pm(c1, rng), _pm(c2, rng)]
        OX = np.array(OX[:NP]); OF = ev.batch(OX)
        UX = np.vstack([X, OX]); UF = np.vstack([FX, OF])
        rk, cdu = _rank_crowd(UF)
        order = np.lexsort((-cdu, rk))[:NP]
        X, FX = UX[order], UF[order]
        rank, cd = _rank_crowd(FX)
        AX, AF = archive_update(AX, AF, X, FX, NARCH)
        if g % SNAP_EVERY == 0:
            hist.append(AF.copy())
    return _result(AX, AF, hist, t0, ev)


# ---------------------------------------------------------------- MOEA/D-DE
def _weights(n, m=3):
    H = 7
    W = [(i / H, j / H, (H - i - j) / H) for i in range(H + 1) for j in range(H + 1 - i)]
    W = np.array(W)
    rng = np.random.default_rng(12345)
    while len(W) < n:  # add interior vectors up to the population size
        w = rng.dirichlet(np.ones(m)); W = np.vstack([W, w])
    return W[:n]


def moead(ev, rng, T=10, delta=0.9, nr=2, F=0.5, CR=1.0):
    """MOEA/D-DE (Li and Zhang, 2009) with normalised Tchebycheff aggregation."""
    t0 = time.perf_counter()
    D = ev.D
    W = np.maximum(_weights(NP), 1e-6)
    B = np.argsort(((W[:, None, :] - W[None, :, :]) ** 2).sum(-1), axis=1)[:, :T]
    X = rng.random((NP, D)); FX = ev.batch(X)
    z = FX.min(0); znad = FX.max(0)
    AX, AF = archive_update(None, None, X, FX, NARCH)
    hist = [AF.copy()]

    def g_te(f, w):
        span = np.where(znad - z > 0, znad - z, 1.0)
        return np.max(w * (f - z) / span)
    for gen in range(1, G + 1):
        for i in rng.permutation(NP):
            P = B[i] if rng.random() < delta else np.arange(NP)
            r1, r2, r3 = rng.choice(P, 3, replace=False)
            v = X[r1] + F * (X[r2] - X[r3])
            mask = rng.random(D) <= CR; mask[rng.integers(D)] = True
            u = np.clip(np.where(mask, v, X[i]), 0, 1)
            u = _pm(u, rng)
            fu = ev(u)
            z = np.minimum(z, fu)
            c = 0
            for j in rng.permutation(P):
                if c >= nr:
                    break
                if g_te(fu, W[j]) <= g_te(FX[j], W[j]):
                    X[j] = u; FX[j] = fu; c += 1
        znad = FX.max(0)
        AX, AF = archive_update(AX, AF, X, FX, NARCH)
        if gen % SNAP_EVERY == 0:
            hist.append(AF.copy())
    return _result(AX, AF, hist, t0, ev)


# ---------------------------------------------------------------- MOGWO
def _grid_index(F, ngrid=10, alpha=0.1):
    lo = F.min(0); hi = F.max(0); span = hi - lo
    lo = lo - alpha * span; hi = hi + alpha * span
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    cell = np.clip(((F - lo) / span * ngrid).astype(int), 0, ngrid - 1)
    return cell[:, 0] * ngrid * ngrid + cell[:, 1] * ngrid + cell[:, 2]


def mogwo(ev, rng, beta=4.0, gamma=2.0):
    """Multi-objective grey wolf optimiser (Mirjalili et al., 2016): hypercube-grid
    archive, leader selection biased to sparse cells, removal biased to crowded cells."""
    t0 = time.perf_counter()
    D = ev.D
    X = rng.random((NP, D)); FX = ev.batch(X)

    def arch_update(AX, AF, X, F):
        X2 = np.vstack([AX, X]) if AX is not None else X.copy()
        F2 = np.vstack([AF, F]) if AF is not None else F.copy()
        _, u = np.unique(np.round(F2, 9), axis=0, return_index=True); u = np.sort(u)
        X2, F2 = X2[u], F2[u]
        m = nd_mask(F2); X2, F2 = X2[m], F2[m]
        while len(F2) > NARCH:
            gi = _grid_index(F2); cells, cnt = np.unique(gi, return_counts=True)
            pr = cnt ** gamma; pr = pr / pr.sum()
            c = rng.choice(cells, p=pr); members = np.where(gi == c)[0]
            k = rng.choice(members)
            X2 = np.delete(X2, k, 0); F2 = np.delete(F2, k, 0)
        return X2, F2

    def leaders(AF, k=3):
        gi = _grid_index(AF); cells, cnt = np.unique(gi, return_counts=True)
        chosen = []; excluded = set()
        for _ in range(k):
            cand = [t for t in range(len(cells)) if cells[t] not in excluded]
            if not cand:
                cand = list(range(len(cells)))
            cand = np.array(cand)
            pr = np.exp(-beta * cnt[cand].astype(float)); pr = pr / pr.sum()
            t = cand[rng.choice(len(cand), p=pr)]
            members = np.where(gi == cells[t])[0]
            chosen.append(rng.choice(members)); excluded.add(cells[t])
        return chosen

    AX, AF = arch_update(None, None, X, FX)
    hist = [AF.copy()]
    for g in range(1, G + 1):
        a = 2.0 - 2.0 * g / G
        la, lb, ld = leaders(AF)
        Xa, Xb, Xd = AX[la], AX[lb], AX[ld]
        newX = np.empty_like(X)
        for i in range(NP):
            acc = np.zeros(D)
            for L in (Xa, Xb, Xd):
                A = 2 * a * rng.random(D) - a; Cc = 2 * rng.random(D)
                acc += L - A * np.abs(Cc * L - X[i])
            newX[i] = np.clip(acc / 3.0, 0, 1)
        X = newX; FX = ev.batch(X)
        AX, AF = arch_update(AX, AF, X, FX)
        if g % SNAP_EVERY == 0:
            hist.append(AF.copy())
    return _result(AX, AF, hist, t0, ev)


# ---------------------------------------------------------------- random keys + decoder
def random_search(ev, rng):
    t0 = time.perf_counter()
    AX, AF = None, None; hist = []
    for g in range(G + 1):
        X = rng.random((NP, ev.D)); F = ev.batch(X)
        AX, AF = archive_update(AX, AF, X, F, NARCH)
        if g % SNAP_EVERY == 0:
            hist.append(AF.copy())
    return _result(AX, AF, hist, t0, ev)


# ---------------------------------------------------------------- MO-ADE (proposed)
def moade2(ev, rng, param="shade", strat="adaptive", accept="decomp", T=10, delta=0.9, nr=2,
           H=5, p_best=0.2, p_min=0.1, F_fix=0.5, CR_fix=0.5, tau=0.1):
    """Revised MO-ADE.
    param : 'shade' success-history adaptation of F_i, CR_i weighted by subproblem improvement
            'jde'   self-adaptive refresh (tau=0.1) retained only by successful trials
            'fixed' F=F_fix, CR=CR_fix
    strat : 'adaptive' improvement-credited choice between rand/1 and current-to-pbest/1
            'fixed' 0.5/0.5 draw ; 'rand1' rand/1 only
    accept: 'decomp' neighbourhood replacement on normalised Tchebycheff subproblems
            'pareto' parent-only Pareto acceptance of the earlier version"""
    t0 = time.perf_counter()
    D = ev.D
    W = np.maximum(_weights(NP), 1e-6)
    B = np.argsort(((W[:, None, :] - W[None, :, :]) ** 2).sum(-1), axis=1)[:, :T]
    X = rng.random((NP, D)); FX = ev.batch(X)
    z = FX.min(0); znad = FX.max(0)
    Fi = rng.uniform(0.1, 1.0, NP); CRi = rng.uniform(0.0, 1.0, NP)
    MF = np.full(H, 0.5); MCR = np.full(H, 0.5); hk = 0
    AX, AF = archive_update(None, None, X, FX, NARCH)
    hist = [AF.copy()]; p = np.array([0.5, 0.5])
    p_tr = [p.copy()]; F_tr = [0.5]; CR_tr = [0.5]

    def gte(F, w):
        span = np.where(znad - z > 0, znad - z, 1.0)
        return np.max(w * (F - z) / span, axis=-1)
    for gen in range(1, G + 1):
        if param == "shade":
            r = rng.integers(0, H, NP); Fn = np.empty(NP)
            for i in range(NP):
                f = -1.0
                while f <= 0:
                    f = MF[r[i]] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                Fn[i] = min(f, 1.0)
            CRn = np.clip(rng.normal(MCR[r], 0.1), 0.0, 1.0)
        elif param == "jde":
            Fn = np.where(rng.random(NP) < tau, rng.uniform(0.1, 1.0, NP), Fi)
            CRn = np.where(rng.random(NP) < tau, rng.uniform(0.0, 1.0, NP), CRi)
        else:
            Fn = np.full(NP, F_fix); CRn = np.full(NP, CR_fix)
        if strat == "adaptive":
            use1 = rng.random(NP) < p[0]
        elif strat == "fixed":
            use1 = rng.random(NP) < 0.5
        else:
            use1 = np.ones(NP, bool)
        n = np.zeros(2); s = np.zeros(2)
        sF, sCR, sw = [], [], []
        npool = max(1, int(np.ceil(p_best * len(AF))))
        for i in rng.permutation(NP):
            P = B[i] if (accept == "decomp" and rng.random() < delta) else np.arange(NP)
            cand = P[P != i] if len(P[P != i]) >= 3 else np.delete(np.arange(NP), i)
            r1, r2, r3 = rng.choice(cand, 3, replace=False)
            if use1[i]:
                v = X[r1] + Fn[i] * (X[r2] - X[r3])
            else:
                if accept == "decomp":   # p-best w.r.t. this individual's own subproblem
                    pool = np.argsort(gte(AF, W[i]), kind="stable")[:npool]
                else:                    # p-best by crowding distance (earlier version)
                    pool = np.argsort(-crowding(AF), kind="stable")[:npool]
                xb = AX[pool[rng.integers(len(pool))]]
                v = X[i] + Fn[i] * (xb - X[i]) + Fn[i] * (X[r1] - X[r2])
            np.clip(v, 0.0, 1.0, out=v)
            mask = rng.random(D) <= CRn[i]; mask[rng.integers(D)] = True
            u = np.where(mask, v, X[i])
            fu = ev(u)
            k = 0 if use1[i] else 1; n[k] += 1
            gain = 0.0
            if accept == "decomp":
                z = np.minimum(z, fu)
                c = 0
                for j in rng.permutation(P):
                    if c >= nr:
                        break
                    go, gn = gte(FX[j], W[j]), gte(fu, W[j])
                    if gn <= go:
                        gain += go - gn
                        X[j] = u; FX[j] = fu; Fi[j] = Fn[i]; CRi[j] = CRn[i]; c += 1
                succ = c > 0
            else:
                if dominates(fu, FX[i]):
                    succ, w = True, 1.0
                elif (not dominates(FX[i], fu)) and rng.random() < 0.5 and not np.array_equal(fu, FX[i]):
                    succ, w = True, 0.5
                else:
                    succ, w = False, 0.0
                if succ:
                    X[i] = u; FX[i] = fu; Fi[i] = Fn[i]; CRi[i] = CRn[i]; gain = w
            if succ:
                s[k] += gain if accept == "decomp" else gain
                if gain > 0:
                    sF.append(Fn[i]); sCR.append(CRn[i]); sw.append(gain)
        if strat == "adaptive":
            q = np.divide(s, n, out=np.zeros(2), where=n > 0)
            if q.sum() > 0:
                pt = p_min + (1 - 2 * p_min) * q / q.sum(); p = pt / pt.sum()
        if param == "shade" and sF:
            w = np.array(sw) / np.sum(sw); fF = np.array(sF); fC = np.array(sCR)
            MF[hk] = np.sum(w * fF ** 2) / np.sum(w * fF); MCR[hk] = np.sum(w * fC); hk = (hk + 1) % H
        if accept == "decomp":
            znad = FX.max(0)
        AX, AF = archive_update(AX, AF, X, FX, NARCH)
        if gen % SNAP_EVERY == 0:
            hist.append(AF.copy())
        p_tr.append(p.copy())
        F_tr.append(MF.mean() if param == "shade" else Fn.mean())
        CR_tr.append(MCR.mean() if param == "shade" else CRn.mean())
    res = _result(AX, AF, hist, t0, ev)
    res.update(p_trace=np.array(p_tr), F_trace=np.array(F_tr), CR_trace=np.array(CR_tr))
    return res

"""Pareto utilities: dominance, non-dominated filtering, sorting, crowding, archive,
3-D hypervolume and IGD."""
import numpy as np
from numba import njit


@njit(cache=True)
def dominates(a, b):
    better = False
    for k in range(a.shape[0]):
        if a[k] > b[k]:
            return False
        if a[k] < b[k]:
            better = True
    return better


@njit(cache=True)
def nd_mask(F):
    n = F.shape[0]
    mask = np.ones(n, np.bool_)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(F[j], F[i]):
                mask[i] = False
                break
    return mask


@njit(cache=True)
def nondominated_sort(F):
    n = F.shape[0]
    rank = np.full(n, -1, np.int64)
    S = np.zeros((n, n), np.bool_)
    cnt = np.zeros(n, np.int64)
    for i in range(n):
        for j in range(n):
            if i != j:
                if dominates(F[i], F[j]):
                    S[i, j] = True
                elif dominates(F[j], F[i]):
                    cnt[i] += 1
    r = 0
    current = np.where(cnt == 0)[0]
    while current.shape[0] > 0:
        for i in current:
            rank[i] = r
        nxt = []
        for i in current:
            for j in range(n):
                if S[i, j]:
                    cnt[j] -= 1
                    if cnt[j] == 0:
                        nxt.append(j)
        current = np.array(nxt, np.int64)
        r += 1
    return rank


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(F[:, k], kind="stable")
        rng = F[o[-1], k] - F[o[0], k]
        d[o[0]] = d[o[-1]] = np.inf
        if rng <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / rng
    return d


def unique_rows(F):
    _, idx = np.unique(np.round(F, 9), axis=0, return_index=True)
    return np.sort(idx)


def archive_update(AX, AF, X, F, cap=50):
    """ND(A U P) after removing duplicate objective vectors, truncated by crowding distance."""
    X2 = np.vstack([AX, X]) if AX is not None else X.copy()
    F2 = np.vstack([AF, F]) if AF is not None else F.copy()
    u = unique_rows(F2); X2, F2 = X2[u], F2[u]
    m = nd_mask(F2); X2, F2 = X2[m], F2[m]
    if len(F2) > cap:
        cd = crowding(F2)
        keep = np.argsort(-cd, kind="stable")[:cap]
        X2, F2 = X2[keep], F2[keep]
    return X2, F2


# ---------------- indicators ----------------
def hv2d(P, ref):
    """P: points (n,2) all < ref, minimisation."""
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv = 0.0; best_y = ref[1]
    for x, y in P:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hv3d(P, ref=(1.1, 1.1, 1.1)):
    ref = np.asarray(ref, float)
    P = np.asarray(P, float)
    P = P[np.all(P < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 2])]
    hv = 0.0
    for i in range(len(P)):
        z0 = P[i, 2]; z1 = P[i + 1, 2] if i + 1 < len(P) else ref[2]
        if z1 > z0:
            S = P[:i + 1, :2]
            S = S[nd_mask(S)]
            hv += hv2d(S, ref[:2]) * (z1 - z0)
    return hv


def igd(front, ref_front):
    d = np.sqrt(((ref_front[:, None, :] - front[None, :, :]) ** 2).sum(-1))
    return d.min(axis=1).mean()


def normalise(fronts):
    """fronts: dict name -> (n,3). Normalise by extrema of the union."""
    U = np.vstack(list(fronts.values()))
    lo = U.min(0); hi = U.max(0); span = np.where(hi - lo > 0, hi - lo, 1.0)
    return {k: (v - lo) / span for k, v in fronts.items()}, lo, span

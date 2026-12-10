"""Post-placement demand-perturbation analysis: overload (SLA-violation proxy)
and the number of VM migrations needed to clear it."""
import numpy as np
from numba import njit


@njit(cache=True)
def perturb_eval(assign, dc, C, factors):
    """factors: (K, N) multiplicative CPU-demand perturbations.
    Returns mean fraction of active hosts overloaded, mean migrations needed,
    fraction of scenarios with any overload, mean overloaded-host count."""
    K, N = factors.shape; M = C.shape[0]
    active = np.zeros(M, np.int8)
    for v in range(N):
        active[assign[v]] = 1
    nact = active.sum()
    frac_ol = 0.0; migr = 0.0; anyol = 0.0; nol_tot = 0.0
    for k in range(K):
        load = np.zeros(M)
        for v in range(N):
            load[assign[v]] += dc[v] * factors[k, v]
        nol = 0; mig = 0
        for j in range(M):
            if active[j] == 1 and load[j] > C[j]:
                nol += 1
                # remove the largest VMs first until the host fits again
                dem = np.empty(N); c = 0
                for v in range(N):
                    if assign[v] == j:
                        dem[c] = dc[v] * factors[k, v]; c += 1
                d = np.sort(dem[:c])[::-1]
                ex = load[j] - C[j]; t = 0
                while ex > 0 and t < c:
                    ex -= d[t]; t += 1; mig += 1
        frac_ol += nol / nact; migr += mig; nol_tot += nol
        if nol > 0:
            anyol += 1.0
    return frac_ol / K, migr / K, anyol / K, nol_tot / K


def make_factors(N, seed, K=200, sigma=0.2):
    rng = np.random.default_rng(seed)
    return np.exp(sigma * rng.standard_normal((K, N)) - 0.5 * sigma ** 2)

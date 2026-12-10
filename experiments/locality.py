"""Locality of the 2N random-key encoding under the feasibility-preserving decoder:
how many VM-to-host assignments change when k keys are perturbed."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import numpy as np, pickle
from vmp import make_instance, Evaluator

out = {}
for N in (200, 1000, 2000):
    inst = make_instance(N, 90000 + N)
    ev = Evaluator(inst)
    rng = np.random.default_rng(N)
    rows = []
    for seg in ("host", "order"):
        for k in (1, 10, 100):
            for sigma in (0.01, 0.1):
                ch, df1, df3 = [], [], []
                for t in range(200):
                    x = rng.random(2 * N)
                    f0, a0 = ev(x, keep_assign=True)
                    y = x.copy()
                    idx = rng.choice(N, min(k, N), replace=False) + (N if seg == "host" else 0)
                    y[idx] = np.clip(y[idx] + sigma * rng.standard_normal(len(idx)), 0, 1)
                    f1, a1 = ev(y, keep_assign=True)
                    ch.append(np.mean(a0 != a1)); df1.append(abs(f1[0] - f0[0]) / f0[0]); df3.append(abs(f1[2] - f0[2]))
                rows.append((seg, k, sigma, np.mean(ch), np.mean(df1), np.mean(df3)))
    # baseline: two independent random vectors
    ch = []
    for t in range(200):
        _, a0 = ev(rng.random(2 * N), keep_assign=True); _, a1 = ev(rng.random(2 * N), keep_assign=True)
        ch.append(np.mean(a0 != a1))
    out[N] = dict(rows=rows, random=np.mean(ch))
    print(N, "random pair changed:", round(np.mean(ch), 4))
    for r in rows:
        print("  ", r[0], "k=", r[1], "sigma=", r[2], "changed=%.4f dP=%.5f dPM=%.3f" % r[3:])
pickle.dump(out, open(RESULTS / "locality.pkl", "wb"))

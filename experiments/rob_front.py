"""Overload exposure of every archive member (MO-ADE, MOEA/D-DE) + PABFD, same instances/seeds as main grid."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from paths import RESULTS, RAW, FIGURES
import numpy as np, pickle, sys
from vmp import make_instance, Evaluator, pabfd, objectives_from_assign
from robust import perturb_eval, make_factors
from run_grid import METHODS, MID, SCALES
import algos
N=int(sys.argv[1]); out=[]
for r in range(10):
    s=SCALES.index(N); seed=1000*s+r
    inst=make_instance(N,seed); fac=make_factors(N,seed+7)
    a=np.empty(N,np.int64); pabfd(inst['C'],inst['R'],inst['Pi'],inst['Pm'],inst['dc'],inst['dr'],a)
    fp=objectives_from_assign(a,inst['C'],inst['R'],inst['Pi'],inst['Pm'],inst['dc'],inst['dr'],1e-6)
    rec=dict(r=r,pabfd=(fp,perturb_eval(a,inst['dc'],inst['C'],fac)),methods={})
    for m in ('MO-ADE','MOEA/D'):
        ev=Evaluator(inst); res=METHODS[m](ev,np.random.default_rng([seed,MID[m],77]))
        pts=[]
        for x,f in zip(res['X'],res['F']):
            _,asg=ev(x,keep_assign=True); pts.append((f,perturb_eval(asg,inst['dc'],inst['C'],fac)))
        rec['methods'][m]=pts
    out.append(rec); print(N,r,flush=True)
pickle.dump(out,open(RAW / f'robfront_N{N}.pkl','wb'))

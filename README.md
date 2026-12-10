# MO-ADE: Improvement-Credited Adaptive Differential Evolution for Multi-Objective Virtual Machine Placement

This repository contains the complete code, raw results and figures for the paper

> S. AbdElhalim, M. Arafa, H. El-Ghaish, *MO-ADE: Improvement-Credited Adaptive Differential Evolution for Multi-Objective Virtual Machine Placement in Heterogeneous Cloud Data Centers* (submitted).

Every number, table and figure in the paper can be regenerated from this repository. All experiments are deterministic: the same seeds give the same archives on any machine.

---

## What MO-ADE does

MO-ADE places $N$ virtual machines on $M$ heterogeneous servers. It minimises three objectives at the same time:

- $f_1$: total power (W)
- $f_2$: CPU–RAM residual imbalance
- $f_3$: number of active servers

It returns a Pareto front of capacity-feasible placements. Its four main components are:

1. **Dual-segment random-key encoding.** A vector $\mathbf{x}\in[0,1]^{2N}$ holds VM order keys and host keys.
2. **Feasibility-preserving decoder.** A two-tier repair (`src/vmp.py`, Algorithm 1 in the paper) places each VM on an active host first and opens a new host only when needed. Every evaluated placement satisfies the CPU and RAM limits.
3. **Decomposition-guided acceptance.** The problem is split into normalised Tchebycheff subproblems, and a trial replaces up to two neighbouring subproblem solutions it improves.
4. **Improvement-based credit.** The improvement $\Delta_i$ a trial achieves on the subproblems it replaces drives three things: the success-history adaptation of $F$ and $CR$, the choice between `DE/rand/1` and `DE/current-to-pbest/1`, and the choice of the $p$-best guide.

---

## Repository layout

```
moade-vmp/
├── src/                      core library
│   ├── vmp.py                instance generator, decoder (Algorithm 1), objectives, PABFD
│   ├── algos.py              MO-ADE (moade2) and ablation variants, MODE, NSGA-II,
│   │                         MOEA/D-DE, MOGWO, random-key search
│   ├── pareto.py             dominance, non-dominated sorting, crowding, archive, HV, IGD
│   ├── robust.py             demand-perturbation analysis (overload, migrations)
│   └── paths.py              repository-relative paths
├── experiments/              scripts that RUN the algorithms
│   ├── run_grid.py           main benchmark: 10 scales x 30 instances, all methods
│   ├── run_extra.py          workload families, decoder-constant sensitivity, 4,000/8,000 VMs
│   ├── locality.py           locality of the random-key encoding
│   ├── rob_front.py          overload exposure of every archive member
│   └── calibrate.py          calibration of MO-ADE settings on separate instances
├── analysis/                 scripts that turn raw results into tables and figures
│   ├── analyse.py            loading, per-instance normalisation, HV / IGD
│   ├── report.py             statistics -> results/summary.json
│   ├── tables.py             main LaTeX tables -> results/tables.json
│   ├── extra_tables.py       families / sensitivity / large-scale tables
│   ├── fig_results.py        Figures 3, 5, 7, 8
│   └── fig_v3.py             Figures 4, 6, 9, 10, 11
├── figures/                  all paper figures (vector PDF + 600 dpi PNG)
│   └── tikz/                 TikZ sources of Figures 1 and 2
├── paper/                    LaTeX source of the manuscript (elsarticle) and bibliography
├── results/
│   ├── summary.json          every statistic quoted in the paper
│   ├── tables.json           LaTeX bodies of the result tables
│   ├── extra_info.json       families, sensitivity and large-scale statistics
│   ├── locality.pkl          encoding-locality measurements
│   └── raw/                  per-instance archives (one pickle per instance)
│       ├── grid/             300 main instances (uniform workload)
│       ├── families/         bimodal and heavy-tailed workloads
│       ├── const/            decoder-constant sensitivity
│       ├── large/            4,000 and 8,000 VMs
│       └── robfront_N*.pkl   overload of every archived placement
├── run_all.sh                reproduce everything
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/<your-account>/moade-vmp.git
cd moade-vmp
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

The results were produced with Python 3.13, NumPy 2.5, SciPy 1.18, Numba 0.68 and Matplotlib 3.11.

---

## Quick start

Run MO-ADE on one instance:

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from vmp import make_instance, Evaluator
import algos

inst = make_instance(N=500, seed=1)          # 500 VMs on the 500-server cluster
ev   = Evaluator(inst)                        # feasibility-preserving decoder
res  = algos.moade2(ev, np.random.default_rng(0))
print(res["F"])                               # archive: rows of (power W, imbalance, active PMs)
```

To get the VM-to-server placement of any archive member:

```python
f, assign = ev(res["X"][0], keep_assign=True)  # assign[v] = server index of VM v
```

---

## Reproducing the paper

Everything:

```bash
bash run_all.sh            # uses 2 worker processes; edit WORKERS inside to change
```

Step by step:

| Step | Command | Produces | Paper |
|---|---|---|---|
| Main benchmark | `python experiments/run_grid.py <id> <n_workers>` | `results/raw/grid/` | Sec. 6.2–6.7 |
| Workload families | `python experiments/run_extra.py families 0 1` | `results/raw/families/` | Sec. 6.11, Table 16 |
| Decoder constants | `python experiments/run_extra.py const 0 1` | `results/raw/const/` | Sec. 6.12, Table 17 |
| 4,000 / 8,000 VMs | `python experiments/run_extra.py large 0 1` | `results/raw/large/` | Sec. 6.9, Table 14 |
| Encoding locality | `python experiments/locality.py` | `results/locality.pkl` | Sec. 6.8 |
| Front-wide robustness | `python experiments/rob_front.py 200` (and `1000`, `2000`) | `results/raw/robfront_N*.pkl` | Sec. 6.10, Fig. 11 |
| Statistics | `python analysis/report.py` | `results/summary.json` | Tables 5–13, 15, 18 |
| Tables | `python analysis/tables.py && python analysis/extra_tables.py` | `results/tables.json` | all result tables |
| Figures | `python analysis/fig_results.py && python analysis/fig_v3.py` | `figures/` | Figs. 3–11 |
| Calibration (optional) | `python experiments/calibrate.py` | console | Sec. 6.1 |

Experiment scripts skip instances whose result file already exists. To re-run from scratch, delete the corresponding folder in `results/raw/`.

**Run time.** These times are single-thread on a standard cloud VM:
- Main benchmark (300 instances, 10 methods): about 3 h on one core, or about 1.5 h with two workers.
- Supplementary experiments: about 1.5 h.
- Analysis and figures: a few minutes.

The manuscript itself can be compiled from `paper/` (it reads the figures from `figures/`; the `elsarticle` class is part of TeX Live):

```bash
cd paper && pdflatex MO_ADE && bibtex MO_ADE && pdflatex MO_ADE && pdflatex MO_ADE
```

Figures 1 and 2 are TikZ drawings. To rebuild them:

```bash
cd figures/tikz && pdflatex Figure1_MOADE_workflow.tex && pdflatex Figure2_DE_baseline.tex
```

---

## Experimental protocol (summary)

- **Cluster:** 500 servers in three classes:

  | Class | Units | CPU (MIPS) | RAM (GB) | $P^{idle}$ / $P^{max}$ (W) |
  |---|---|---|---|---|
  | Type 1 | 200 | 1,860 | 8 | 117 / 250 |
  | Type 2 | 200 | 2,660 | 16 | 135 / 300 |
  | Type 3 | 100 | 3,200 | 32 | 160 / 380 |

  The scalability study replicates the cluster to 1,000 and 2,000 servers.
- **Workload:** $N \in \{100,200,400,600,800,1000,1200,1500,1800,2000\}$ VMs. CPU demand is drawn uniformly from 200–850 MIPS and RAM from 1–4 GB. Instance seed = `1000*s + r` for scale index `s` and run `r`.
- **Budget:** every population-based method uses $N_P=40$ and $G=60$, i.e. 2,440 decoder calls, with an archive of 50.
- **Indicators:** hypervolume with per-instance min–max normalisation across the compared methods and reference point (1.1, 1.1, 1.1), plus IGD against the non-dominated union of all archives.
- **Statistics:** Friedman tests, Wilcoxon signed-rank tests (pooled over 300 instances and blocked by scale) with Holm adjustment, and a Nemenyi critical-difference diagram.
- **Calibration:** MO-ADE settings were fixed on separate instances (seeds `50000+N+r`) that are never used in the evaluation.

---

## Main results

Results on 300 instances, $M = 500$:

| Method | Mean HV ↑ | Mean IGD ↓ | Mean rank (1 = best) |
|---|---|---|---|
| **MO-ADE** | **1.0379** | **0.0436** | **1.27** |
| MOEA/D-DE | 1.0194 | 0.0484 | 1.73 |
| MODE | 0.3056 | 0.3876 | 3.32 |
| MOGWO | 0.2738 | 0.4668 | 3.68 |
| NSGA-II | 0.0980 | 0.6330 | 5.37 |
| PABFD | 0.0737 | 0.9162 | 5.62 |

In 282 of the 300 instances, MO-ADE's archive contains a placement that dominates the PABFD placement on all three objectives, with up to 20.6% less power and 41% fewer active servers.

---

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The citation will be updated with the journal reference once the paper is published.

## License

MIT. See `LICENSE`.

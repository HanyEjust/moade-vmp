# MO-ADE — MATLAB implementation

A MATLAB port of the Python code in this repository. It covers the benchmark model, the decoder, MO-ADE, all baselines and ablation variants, the robustness analysis, the statistics, and the figures.
No toolbox is needed. The code runs in MATLAB R2019b or later, and also in GNU Octave 7 or later.

> The numbers reported in the paper come from the Python/Numba implementation (`src/`, `experiments/`, `analysis/`).
> This port uses the same instances, model and algorithm settings. Because MATLAB's random-number generator differs from NumPy's, the optimisers' runs are statistically equivalent but not bit-identical.

## Quick start

```matlab
cd matlab
setup_paths
test_against_python      % checks the port against values produced by the Python code
demo_moade               % MO-ADE vs MOEA/D-DE vs PABFD on one paper instance
```

## Reproducing the experiments

```matlab
run_grid                         % 10 scales x 30 instances x 10 methods  (Section 5)
run_grid([100 200 400], 5)       % smaller subset
run_grid([], [], w, n)           % worker w of n: start n MATLAB sessions in parallel
run_extra('families')            % bimodal and heavy-tailed demand families
run_extra('const')               % decoder constants a, b, epsilon
run_extra('large')               % N = 4000 and N = 8000
rob_front(1000)                  % overload exposure of every archive member
locality_study                   % locality of the random-key encoding
S = analyse_results('grid');     % HV/IGD tables, Friedman, Wilcoxon + Holm, Nemenyi CD
make_figures('grid')             % result figures (PNG 600 dpi + PDF) in matlab/figures/
```

Results are saved in `matlab/results/<experiment>/`, with one `.mat` file per instance.

## Same instances as the paper

`matlab/instances/` holds the 370 benchmark instances of the paper, exported from Python by `tools/export_instances.py`. Each file stores the VM demands, the host order, and PABFD's tie order.
`make_instance(N, seed)` loads the exported instance when it exists, so MATLAB optimises exactly the instances used in the paper. For any other `(N, seed)`, it generates a new instance from the same distributions.

## Verified agreement with Python

`tests/test_against_python.m` compares the port with reference values saved by `tools/export_reference.py` at N = 100, 1000 and 2000. The following agree **exactly**:
- decoder objectives and VM-to-host assignments, including the two-tier repair;
- PABFD assignments;
- objective evaluation and overload/migration counts;
- the non-dominated filter, non-dominated sorting and crowding distance;
- the archive update;
- HV and IGD.

The statistics functions reproduce scipy's Friedman test and Wilcoxon signed-rank test (approximate and exact).
MO-ADE's 40 weight vectors and its neighbourhood matrix are copied from the Python run, so the subproblems are identical.

## Files

| Folder | Content |
|---|---|
| `core/` | `make_instance`, `decode_keys` (Algorithm 1), `Evaluator`, `objectives_from_assign`, `pabfd`, `perturb_eval`, `make_factors`, `moade_config` |
| `pareto/` | `dominates`, `nd_mask`, `nondominated_sort`, `crowding_distance`, `archive_update`, `hv3d`, `igd_metric`, `group_metrics` |
| `algorithms/` | `moade` (proposed, plus the options for the ablations), `mode_de`, `nsga2`, `moead_de`, `mogwo`, `random_search`, `tch_weights`, `tch_neighbours`, `poly_mutation` |
| `experiments/` | `run_instance`, `run_grid`, `run_extra`, `rob_front`, `locality_study`, `run_method` |
| `analysis/` | `analyse_results`, `make_figures`, `friedman_test`, `wilcoxon_test`, `holm_adjust`, `tied_rank`, `load_results` |
| `tests/` | `test_against_python` + `python_reference.mat` |

## Method names → calls

| Paper | MATLAB |
|---|---|
| MO-ADE | `moade(ev)` |
| w/o-PA | `moade(ev,'param','fixed')` |
| w/o-SS | `moade(ev,'strat','fixed')` |
| jDE-PA | `moade(ev,'param','jde')` |
| Pareto-acc | `moade(ev,'accept','pareto')` |
| MODE | `mode_de(ev)` |
| NSGA-II | `nsga2(ev)` |
| MOEA/D-DE | `moead_de(ev)` |
| MOGWO | `mogwo(ev)` |
| RK-Random | `random_search(ev)` |
| PABFD | `pabfd(inst)` |

Every optimiser returns a struct with the archive (`X`, `F`), snapshots every 5 generations (`hist`), run time, decoder calls and repair statistics. `moade` also returns `p_trace`, `F_trace` and `CR_trace`.

## Run time

MATLAB's JIT is slower than Numba. One run at N = 100 takes about 5–10 s, and the full grid takes many hours on one core, so use `run_grid([], [], w, n)` across several sessions.

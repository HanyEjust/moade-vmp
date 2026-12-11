function run_grid(scales, runs, worker, nworkers)
%RUN_GRID  Main benchmark: 10 scales x 30 instances x all methods (Section 5).
%   run_grid()                       full grid (long: hours in MATLAB)
%   run_grid([100 200], 3)           a quick subset
%   run_grid([], [], w, n)           worker w of n (start several MATLAB sessions)
cfg = moade_config();
if nargin < 1 || isempty(scales), scales = cfg.SCALES; end
if nargin < 2 || isempty(runs), runs = cfg.RUNS; end
if nargin < 3, worker = 0; nworkers = 1; end
j = 0;
for r = 0:runs - 1
    for N = scales
        if mod(j, nworkers) == worker
            s = find(cfg.SCALES == N) - 1;
            fprintf('instance N=%d r=%d\n', N, r);
            run_instance(s, N, r);
        end
        j = j + 1;
    end
end
end

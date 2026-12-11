function run_extra(exp_name, worker, nworkers)
%RUN_EXTRA  Supplementary experiments of the paper.
%   run_extra('families')   bimodal and heavy-tailed demand families (N = 400/1000/1800, 10 runs)
%   run_extra('const')      sensitivity to the decoder constants a, b, epsilon (5 runs)
%   run_extra('large')      N = 4000 (1000 hosts) and N = 8000 (2000 hosts), 5 runs
if nargin < 2, worker = 0; nworkers = 1; end
cfg = moade_config();
MAINM = {'MO-ADE', 'MODE', 'NSGA-II', 'MOEA/D', 'MOGWO'};
jobs = {};
switch exp_name
    case 'families'
        for fam = {'bimodal', 'heavytail'}
            for r = 0:9
                for N = [400 1000 1800]
                    jobs{end + 1} = {find(cfg.SCALES == N) - 1, N, r, 'family', fam{1}, ...
                                     'outdir', 'families', 'methods', MAINM}; %#ok<AGROW>
                end
            end
        end
    case 'const'
        C = {'a0', [0 0.01 1e-6]; 'a05', [0.5 0.01 1e-6]; 'b0', [0.1 0 1e-6]; ...
             'b01', [0.1 0.1 1e-6]; 'eps3', [0.1 0.01 1e-3]};
        for c = 1:size(C, 1)
            for r = 0:4
                for N = [200 1000 2000]
                    jobs{end + 1} = {find(cfg.SCALES == N) - 1, N, r, 'outdir', 'const', ...
                        'methods', {'MO-ADE', 'MODE', 'NSGA-II', 'MOEA/D'}, ...
                        'const', C{c, 2}, 'tag', ['_' C{c, 1}]}; %#ok<AGROW>
                end
            end
        end
    case 'large'
        for r = 0:4
            for NS = [4000 2; 8000 4]'
                jobs{end + 1} = {60 + NS(2), NS(1), r, 'outdir', 'large', 'scale_factor', NS(2), ...
                                 'methods', {'MO-ADE', 'MODE', 'NSGA-II', 'MOEA/D'}}; %#ok<AGROW>
            end
        end
    otherwise
        error('run_extra:name', 'use families | const | large');
end
for j = 1:numel(jobs)
    if mod(j - 1, nworkers) == worker
        a = jobs{j}; run_instance(a{:});
    end
end
end

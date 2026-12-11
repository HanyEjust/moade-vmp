function data = load_results(subdir, family, tag)
%LOAD_RESULTS  All saved instances of one experiment as a struct array
%   with fields N, r, names, res (see run_instance).
cfg = moade_config();
if nargin < 1, subdir = 'grid'; end
if nargin < 2, family = 'uniform'; end
if nargin < 3, tag = ''; end
L = dir(fullfile(cfg.RESDIR, subdir, sprintf('%s%s_N*_r*.mat', family, tag)));
data = struct('N', {}, 'r', {}, 'names', {}, 'res', {});
for k = 1:numel(L)
    S = load(fullfile(L(k).folder, L(k).name)); o = S.out;
    data(end + 1) = struct('N', o.N, 'r', o.r, 'names', {o.names}, 'res', {o.res}); %#ok<AGROW>
end
end

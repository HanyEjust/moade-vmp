function inst = make_instance(N, seed, family, scale_factor)
%MAKE_INSTANCE  One VM placement instance (hosts + VM demands).
%   inst = make_instance(N, seed, family, scale_factor)
%   family: 'uniform' (default) | 'bimodal' | 'heavytail'
%
%   If the file instances/<family>/<family>_N<N>_r<r>.mat exported from Python
%   (python ../tools/export_instances.py) exists for this seed, the identical
%   instance of the paper is loaded (same host order, same demands).
%   Otherwise a new instance is generated with MATLAB's RNG: same distribution,
%   but not the same numbers as the Python study.
if nargin < 3 || isempty(family), family = 'uniform'; end
if nargin < 4 || isempty(scale_factor), scale_factor = 1; end
cfg = moade_config();
[C, R, Pi, Pm] = make_hosts(scale_factor);
M = numel(C);

matfile = instance_file(cfg, N, seed, family, scale_factor);
if ~isempty(matfile) && exist(matfile, 'file')
    S = load(matfile);
    perm = S.perm(:);
    dc = S.dc(:); dr = S.dr(:);
    inst.source = 'python-export';
    if isfield(S, 'pabfd_order'), pord = S.pabfd_order(:); else, pord = []; end
else
    old = rng(); rng(seed, 'twister');   % local seed, caller's stream restored below
    perm = randperm(M)';
    switch family
        case 'uniform'
            dc = randi([200 850], N, 1);
            dr = randi([1 4], N, 1);
        case 'bimodal'
            heavy = rand(N, 1) < 0.5;
            dc = heavy .* randi([650 850], N, 1) + ~heavy .* randi([200 400], N, 1);
            dr = heavy .* 1 + ~heavy .* randi([3 4], N, 1);
            dc = round(dc * 525 / mean(dc));
        case 'heavytail'
            dc = exp(0.6 * randn(N, 1)); dc = 200 + 650 * min(max(dc / quantile_(dc, 0.99), 0), 1);
            dc = min(max(round(dc * 525 / mean(dc)), 200), 850);
            dr = exp(0.6 * randn(N, 1)); dr = 1 + 3 * min(max(dr / quantile_(dr, 0.99), 0), 1);
            dr = min(max(round(dr * 2.5 / mean(dr)), 1), 4);
        otherwise
            error('make_instance:family', 'unknown family %s', family);
    end
    rng(old);
    inst.source = 'matlab-rng';
    pord = [];
end
inst.C = C(perm); inst.R = R(perm); inst.Pi = Pi(perm); inst.Pm = Pm(perm);
inst.dc = double(dc(:)); inst.dr = double(dr(:));
inst.pabfd_order = pord;
inst.N = N; inst.M = M; inst.seed = seed; inst.family = family;
end

function [C, R, Pi, Pm] = make_hosts(sf)
cfg = moade_config(); K = cfg.CLASSES;
C = []; R = []; Pi = []; Pm = [];
for k = 1:size(K, 1)
    u = K(k, 1) * sf;
    C = [C; repmat(K(k, 2), u, 1)]; R = [R; repmat(K(k, 3), u, 1)]; %#ok<AGROW>
    Pi = [Pi; repmat(K(k, 4), u, 1)]; Pm = [Pm; repmat(K(k, 5), u, 1)]; %#ok<AGROW>
end
end

function f = instance_file(cfg, N, seed, family, sf)
% map (N, seed) back to the run index r used when exporting
f = '';
if sf == 1
    s = floor(seed / 1000); r = seed - 1000 * s;
    if s >= 0 && s < numel(cfg.SCALES) && cfg.SCALES(s + 1) == N
        f = fullfile(cfg.INSTDIR, family, sprintf('%s_N%d_r%d.mat', family, N, r));
    end
else
    r = seed - 1000 * (60 + sf);
    f = fullfile(cfg.INSTDIR, 'large', sprintf('uniform_N%d_r%d.mat', N, r));
end
end

function q = quantile_(x, p)
% linear-interpolation quantile (numpy default), toolbox-free
x = sort(x(:)); n = numel(x); h = (n - 1) * p + 1;
lo = floor(h); hi = min(lo + 1, n);
q = x(lo) + (h - lo) * (x(hi) - x(lo));
end

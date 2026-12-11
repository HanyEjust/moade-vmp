function out = run_instance(s_idx, N, r, varargin)
%RUN_INSTANCE  All methods on one instance; saves results/<outdir>/<family><tag>_N<N>_r<r>.mat
%   out = run_instance(s_idx, N, r, 'family','uniform', 'methods',{...}, ...
%                      'const',[0.1 0.01 1e-6], 'tag','', 'scale_factor',1, 'outdir','grid')
%   Seed of the instance: 1000*s_idx + r (as in the Python study).
%   Each method gets its own reproducible stream seeded from (seed, method id).
cfg = moade_config();
o = struct('family', 'uniform', 'methods', {cfg.METHODS}, 'const', cfg.CONST, ...
           'tag', '', 'scale_factor', 1, 'outdir', 'grid', 'overwrite', false);
o = parse_opts(o, varargin{:});
d = fullfile(cfg.RESDIR, o.outdir); if ~exist(d, 'dir'), mkdir(d); end
fn = fullfile(d, sprintf('%s%s_N%d_r%d.mat', o.family, o.tag, N, r));
if exist(fn, 'file') && ~o.overwrite, out = load(fn); out = out.out; return; end

seed = 1000 * s_idx + r;
inst = make_instance(N, seed, o.family, o.scale_factor);
fac = make_factors(N, seed + 7);
out.N = N; out.r = r; out.seed = seed; out.family = o.family; out.source = inst.source;
out.names = {}; out.res = {};

t0 = tic; a = pabfd(inst); tp = toc(t0);
pr.F = objectives_from_assign(a, inst, o.const(3)); pr.time = tp;
pr.rob_minf1 = perturb_eval(a, inst, fac); pr.rob_minf2 = pr.rob_minf1;
out.names{end + 1} = 'PABFD'; out.res{end + 1} = pr;

for k = 1:numel(o.methods)
    name = o.methods{k}; mid = find(strcmp(cfg.METHODS, name)) - 1;
    rng(mod(seed * 100003 + mid * 1009 + 77, 2^32), 'twister');
    ev = Evaluator(inst, o.const);
    res = run_method(name, ev);
    % robustness of two representative members: min power and min imbalance
    [~, i1] = min(res.F(:, 1)); [~, asg] = ev.eval(res.X(i1, :));
    res.rob_minf1 = perturb_eval(asg, inst, fac);
    [~, i2] = min(res.F(:, 2)); [~, asg] = ev.eval(res.X(i2, :));
    res.rob_minf2 = perturb_eval(asg, inst, fac);
    res = rmfield(res, 'X');
    out.names{end + 1} = name; out.res{end + 1} = res;
    fprintf('  %-10s N=%-5d r=%-2d |A|=%2d  min P=%9.1f W  min PM=%4d  %.1fs\n', name, N, r, ...
            size(res.F, 1), min(res.F(:, 1)), min(res.F(:, 3)), res.time);
end
save(fn, 'out', '-v7');
end

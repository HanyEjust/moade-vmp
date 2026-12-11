function rec = rob_front(N, runs)
%ROB_FRONT  Overload exposure of every archive member of MO-ADE and MOEA/D-DE,
%   plus PABFD, on the main-grid instances (robustness/trade-off figure).
if nargin < 2, runs = 10; end
cfg = moade_config(); s = find(cfg.SCALES == N) - 1;
rec = cell(1, runs);
for r = 0:runs - 1
    seed = 1000 * s + r;
    inst = make_instance(N, seed); fac = make_factors(N, seed + 7);
    a = pabfd(inst);
    R.r = r; R.pabfd_f = objectives_from_assign(a, inst); R.pabfd_rob = perturb_eval(a, inst, fac);
    for m = {'MO-ADE', 'MOEA/D'}
        mid = find(strcmp(cfg.METHODS, m{1})) - 1;
        rng(mod(seed * 100003 + mid * 1009 + 77, 2^32), 'twister');
        ev = Evaluator(inst); res = run_method(m{1}, ev);
        pts = zeros(size(res.F, 1), 7);
        for k = 1:size(res.F, 1)
            [f, asg] = ev.eval(res.X(k, :));
            pts(k, :) = [f, perturb_eval(asg, inst, fac)];
        end
        R.(regexprep(m{1}, '\W', '_')) = pts;   % columns: f1 f2 f3 overload migr anyOL nOL
    end
    rec{r + 1} = R; fprintf('rob_front N=%d r=%d\n', N, r);
end
if ~exist(cfg.RESDIR, 'dir'), mkdir(cfg.RESDIR); end
save(fullfile(cfg.RESDIR, sprintf('robfront_N%d.mat', N)), 'rec', '-v7');
end

function res = mode_de(ev, varargin)
%MODE_DE  MODE baseline: DE/rand/1/bin with F = CR = 0.5 and parent-only Pareto
%   acceptance (a non-dominated trial replaces its parent with probability 0.5).
%   Same encoding, decoder and external archive as MO-ADE.
cfg = moade_config();
o = struct('F', 0.5, 'CR', 0.5, 'NP', cfg.NP, 'G', cfg.G, 'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; NP = o.NP; D = ev.D;
X = rand(NP, D); FX = ev.batch(X);
[AX, AF] = archive_update([], [], X, FX, o.NARCH);
hist = {AF};
for g = 1:o.G
    for i = 1:NP
        cand = setdiff(1:NP, i); rr = cand(randperm(NP - 1, 3));
        v = min(max(X(rr(1), :) + o.F * (X(rr(2), :) - X(rr(3), :)), 0), 1);
        mask = rand(1, D) <= o.CR; mask(randi(D)) = true;
        u = X(i, :); u(mask) = v(mask);
        fu = ev.eval(u);
        if dominates(fu, FX(i, :))
            acc = true;
        elseif dominates(FX(i, :), fu)
            acc = false;
        else
            acc = rand < 0.5 && ~isequal(fu, FX(i, :));
        end
        if acc, X(i, :) = u; FX(i, :) = fu; end
    end
    [AX, AF] = archive_update(AX, AF, X, FX, o.NARCH);
    if mod(g, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
end
res = make_result(AX, AF, hist, t0, ev);
end

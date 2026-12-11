function res = moead_de(ev, varargin)
%MOEAD_DE  MOEA/D-DE (Li and Zhang, 2009) with normalised Tchebycheff aggregation:
%   T = 10, delta = 0.9, n_r = 2, DE/rand/1 with F = 0.5, CR = 1.0, then
%   polynomial mutation. Same 40 weight vectors as MO-ADE.
cfg = moade_config();
o = struct('T', 10, 'delta', 0.9, 'nr', 2, 'F', 0.5, 'CR', 1.0, 'NP', cfg.NP, ...
           'G', cfg.G, 'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; NP = o.NP; D = ev.D;
W = max(tch_weights(NP), 1e-6);
B = tch_neighbours(W, o.T);
X = rand(NP, D); FX = ev.batch(X);
z = min(FX, [], 1); znad = max(FX, [], 1);
[AX, AF] = archive_update([], [], X, FX, o.NARCH);
hist = {AF};
for gen = 1:o.G
    for i = randperm(NP)
        if rand < o.delta, P = B(i, :); else, P = 1:NP; end
        rr = P(randperm(numel(P), 3));
        v = X(rr(1), :) + o.F * (X(rr(2), :) - X(rr(3), :));
        mask = rand(1, D) <= o.CR; mask(randi(D)) = true;
        u = X(i, :); u(mask) = v(mask); u = min(max(u, 0), 1);
        u = poly_mutation(u, 20);
        fu = ev.eval(u);
        z = min(z, fu); c = 0;
        for j = P(randperm(numel(P)))
            if c >= o.nr, break; end
            if gte(fu, W(j, :), z, znad) <= gte(FX(j, :), W(j, :), z, znad)
                X(j, :) = u; FX(j, :) = fu; c = c + 1;
            end
        end
    end
    znad = max(FX, [], 1);
    [AX, AF] = archive_update(AX, AF, X, FX, o.NARCH);
    if mod(gen, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
end
res = make_result(AX, AF, hist, t0, ev);
end

function g = gte(F, w, z, znad)
span = znad - z; span(span <= 0) = 1;
g = max(w .* (F - z) ./ span, [], 2);
end

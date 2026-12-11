function res = mogwo(ev, varargin)
%MOGWO  Multi-objective grey wolf optimiser (Mirjalili et al., 2016):
%   hypercube grid (10 divisions, inflation 0.1), leader selection biased to
%   sparse cells (beta = 4), archive removal biased to crowded cells (gamma = 2).
cfg = moade_config();
o = struct('beta', 4, 'gamma', 2, 'ngrid', 10, 'alpha', 0.1, 'NP', cfg.NP, ...
           'G', cfg.G, 'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; NP = o.NP; D = ev.D;
X = rand(NP, D); FX = ev.batch(X);
[AX, AF] = arch_update([], [], X, FX, o);
hist = {AF};
for g = 1:o.G
    a = 2 - 2 * g / o.G;
    L = leaders(AF, 3, o);
    newX = zeros(NP, D);
    for i = 1:NP
        acc = zeros(1, D);
        for l = L
            Ld = AX(l, :);
            A = 2 * a * rand(1, D) - a; Cc = 2 * rand(1, D);
            acc = acc + Ld - A .* abs(Cc .* Ld - X(i, :));
        end
        newX(i, :) = min(max(acc / 3, 0), 1);
    end
    X = newX; FX = ev.batch(X);
    [AX, AF] = arch_update(AX, AF, X, FX, o);
    if mod(g, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
end
res = make_result(AX, AF, hist, t0, ev);
end

function gi = grid_index(F, o)
lo = min(F, [], 1); hi = max(F, [], 1); sp = hi - lo;
lo = lo - o.alpha * sp; hi = hi + o.alpha * sp;
sp = hi - lo; sp(sp <= 0) = 1;
cell_ = min(max(floor((F - lo) ./ sp * o.ngrid), 0), o.ngrid - 1);
gi = cell_(:, 1) * o.ngrid^2 + cell_(:, 2) * o.ngrid + cell_(:, 3);
end

function [X2, F2] = arch_update(AX, AF, X, F, o)
X2 = [AX; X]; F2 = [AF; F];
[~, u] = unique(round(F2 * 1e9) / 1e9, 'rows', 'first'); u = sort(u);
X2 = X2(u, :); F2 = F2(u, :);
m = nd_mask(F2); X2 = X2(m, :); F2 = F2(m, :);
while size(F2, 1) > o.NARCH
    gi = grid_index(F2, o); [cells, ~, id] = unique(gi); cnt = accumarray(id, 1);
    pr = cnt.^o.gamma; pr = pr / sum(pr);
    c = cells(roulette(pr)); members = find(gi == c);
    k = members(randi(numel(members)));
    X2(k, :) = []; F2(k, :) = [];
end
end

function chosen = leaders(AF, k, o)
gi = grid_index(AF, o); [cells, ~, id] = unique(gi); cnt = accumarray(id, 1);
chosen = zeros(1, k); excluded = false(numel(cells), 1);
for t = 1:k
    cand = find(~excluded);
    if isempty(cand), cand = (1:numel(cells))'; end
    pr = exp(-o.beta * cnt(cand)); pr = pr / sum(pr);
    c = cand(roulette(pr));
    members = find(gi == cells(c));
    chosen(t) = members(randi(numel(members))); excluded(c) = true;
end
end

function i = roulette(pr)
i = find(rand <= cumsum(pr), 1, 'first');
if isempty(i), i = numel(pr); end
end

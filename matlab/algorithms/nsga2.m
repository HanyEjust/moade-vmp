function res = nsga2(ev, varargin)
%NSGA2  NSGA-II (Deb et al., 2002): binary tournament, SBX (pc = 0.9, eta_c = 20),
%   polynomial mutation (1/D, eta_m = 20), elitist (mu + lambda) survival.
cfg = moade_config();
o = struct('pc', 0.9, 'eta_c', 20, 'eta_m', 20, 'NP', cfg.NP, 'G', cfg.G, ...
           'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; NP = o.NP; D = ev.D;
X = rand(NP, D); FX = ev.batch(X);
[AX, AF] = archive_update([], [], X, FX, o.NARCH);
hist = {AF};
[rk, cd] = rank_crowd(FX);
for g = 1:o.G
    OX = zeros(NP, D); k = 0;
    while k < NP
        [c1, c2] = sbx(X(tour(rk, cd, NP), :), X(tour(rk, cd, NP), :), o.eta_c, o.pc);
        OX(k + 1, :) = poly_mutation(c1, o.eta_m);
        if k + 2 <= NP, OX(k + 2, :) = poly_mutation(c2, o.eta_m); end
        k = k + 2;
    end
    OF = ev.batch(OX);
    UX = [X; OX]; UF = [FX; OF];
    [r2, c2] = rank_crowd(UF);
    [~, ord] = sortrows([r2, -c2]); ord = ord(1:NP);
    X = UX(ord, :); FX = UF(ord, :);
    [rk, cd] = rank_crowd(FX);
    [AX, AF] = archive_update(AX, AF, X, FX, o.NARCH);
    if mod(g, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
end
res = make_result(AX, AF, hist, t0, ev);
end

function w = tour(rk, cd, NP)
ab = randi(NP, 1, 2); a = ab(1); b = ab(2);
if rk(a) ~= rk(b)
    if rk(a) < rk(b), w = a; else, w = b; end
else
    if cd(a) > cd(b), w = a; else, w = b; end
end
end

function [c1, c2] = sbx(p1, p2, eta, pc)
c1 = p1; c2 = p2;
if rand > pc, return; end
D = numel(p1);
m = rand(1, D) < 0.5; u = rand(1, D);
beta = zeros(1, D);
lo = u <= 0.5;
beta(lo) = (2 * u(lo)).^(1 / (eta + 1));
beta(~lo) = (1 ./ (2 * (1 - u(~lo)))).^(1 / (eta + 1));
a = 0.5 * ((1 + beta) .* p1 + (1 - beta) .* p2);
b = 0.5 * ((1 - beta) .* p1 + (1 + beta) .* p2);
c1(m) = a(m); c2(m) = b(m);
c1 = min(max(c1, 0), 1); c2 = min(max(c2, 0), 1);
end

function [rk, cd] = rank_crowd(F)
rk = nondominated_sort(F); cd = zeros(size(F, 1), 1);
for r = unique(rk)'
    idx = find(rk == r); cd(idx) = crowding_distance(F(idx, :));
end
end

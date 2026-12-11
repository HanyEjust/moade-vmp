function res = moade(ev, varargin)
%MOADE  MO-ADE: improvement-credited adaptive differential evolution (proposed).
%   res = moade(ev)                       full method, as in the paper
%   res = moade(ev, 'param','fixed')      ablation w/o-PA (F = CR = 0.5)
%   res = moade(ev, 'strat','fixed')      ablation w/o-SS (0.5/0.5 strategy draw)
%   res = moade(ev, 'param','jde')        ablation jDE-PA (self-adaptive F, CR)
%   res = moade(ev, 'accept','pareto')    ablation Pareto-acc (parent-only acceptance)
%
%   Components (Section 3 of the paper):
%   * normalised Tchebycheff decomposition, 40 weight vectors, neighbourhood
%     T = 10, mating from the neighbourhood with probability delta = 0.9, at most
%     n_r = 2 replacements per trial;
%   * improvement credit Delta_i = sum of g-decreases over the replaced neighbours;
%   * success-history (H = 5) adaptation of F and CR with Delta-weighted means;
%   * adaptive choice between rand/1 and current-to-pbest/1 (p = 0.2, pbest
%     ranked by the individual's own subproblem), probabilities floored at p_min.
%   Uses MATLAB's global random stream: call rng(seed) before.
cfg = moade_config();
o = struct('param', 'shade', 'strat', 'adaptive', 'accept', 'decomp', 'T', 10, ...
           'delta', 0.9, 'nr', 2, 'H', 5, 'p_best', 0.2, 'p_min', 0.1, ...
           'F_fix', 0.5, 'CR_fix', 0.5, 'tau', 0.1, 'NP', cfg.NP, 'G', cfg.G, ...
           'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; NP = o.NP; D = ev.D; decomp = strcmp(o.accept, 'decomp');

W = max(tch_weights(NP), 1e-6);
B = tch_neighbours(W, o.T);
X = rand(NP, D); FX = ev.batch(X);
z = min(FX, [], 1); znad = max(FX, [], 1);
Fi = 0.1 + 0.9 * rand(NP, 1); CRi = rand(NP, 1);
MF = 0.5 * ones(o.H, 1); MCR = 0.5 * ones(o.H, 1); hk = 1;
[AX, AF] = archive_update([], [], X, FX, o.NARCH);
hist = {AF}; p = [0.5 0.5];
p_tr = p; F_tr = 0.5; CR_tr = 0.5;

for gen = 1:o.G
    % ---- control parameters of this generation's trials
    switch o.param
        case 'shade'
            r = randi(o.H, NP, 1); Fn = zeros(NP, 1);
            for i = 1:NP
                f = -1;
                while f <= 0
                    f = MF(r(i)) + 0.1 * tan(pi * (rand - 0.5));   % Cauchy(M_F, 0.1)
                end
                Fn(i) = min(f, 1);
            end
            CRn = min(max(MCR(r) + 0.1 * randn(NP, 1), 0), 1);     % N(M_CR, 0.1)
        case 'jde'
            Fn = Fi; m = rand(NP, 1) < o.tau; Fn(m) = 0.1 + 0.9 * rand(nnz(m), 1);
            CRn = CRi; m = rand(NP, 1) < o.tau; CRn(m) = rand(nnz(m), 1);
        otherwise
            Fn = o.F_fix * ones(NP, 1); CRn = o.CR_fix * ones(NP, 1);
    end
    % ---- strategy of each trial
    switch o.strat
        case 'adaptive', use1 = rand(NP, 1) < p(1);
        case 'fixed',    use1 = rand(NP, 1) < 0.5;
        otherwise,       use1 = true(NP, 1);
    end
    n = [0 0]; s = [0 0]; sF = []; sCR = []; sw = [];
    npool = max(1, ceil(o.p_best * size(AF, 1)));
    for i = randperm(NP)
        if decomp && rand < o.delta, P = B(i, :); else, P = 1:NP; end
        cand = P(P ~= i);
        if numel(cand) < 3, cand = setdiff(1:NP, i); end
        rr = cand(randperm(numel(cand), 3));
        if use1(i)
            v = X(rr(1), :) + Fn(i) * (X(rr(2), :) - X(rr(3), :));
        else
            if decomp
                [~, pool] = sort(gte(AF, W(i, :), z, znad));
            else
                [~, pool] = sort(-crowding_distance(AF));
            end
            pool = pool(1:npool);
            xb = AX(pool(randi(numel(pool))), :);
            v = X(i, :) + Fn(i) * (xb - X(i, :)) + Fn(i) * (X(rr(1), :) - X(rr(2), :));
        end
        v = min(max(v, 0), 1);
        mask = rand(1, D) <= CRn(i); mask(randi(D)) = true;
        u = X(i, :); u(mask) = v(mask);
        fu = ev.eval(u);
        k = 2 - use1(i); n(k) = n(k) + 1;
        gain = 0; succ = false;
        if decomp
            z = min(z, fu); c = 0;
            for j = P(randperm(numel(P)))
                if c >= o.nr, break; end
                go = gte(FX(j, :), W(j, :), z, znad); gn = gte(fu, W(j, :), z, znad);
                if gn <= go
                    gain = gain + (go - gn);
                    X(j, :) = u; FX(j, :) = fu; Fi(j) = Fn(i); CRi(j) = CRn(i); c = c + 1;
                end
            end
            succ = c > 0;
        else
            if dominates(fu, FX(i, :))
                succ = true; w = 1;
            elseif ~dominates(FX(i, :), fu) && rand < 0.5 && ~isequal(fu, FX(i, :))
                succ = true; w = 0.5;
            end
            if succ
                X(i, :) = u; FX(i, :) = fu; Fi(i) = Fn(i); CRi(i) = CRn(i); gain = w;
            end
        end
        if succ
            s(k) = s(k) + gain;
            if gain > 0
                sF(end + 1) = Fn(i); sCR(end + 1) = CRn(i); sw(end + 1) = gain; %#ok<AGROW>
            end
        end
    end
    % ---- strategy probabilities: mean credit per trial, floored at p_min
    if strcmp(o.strat, 'adaptive')
        q = zeros(1, 2); q(n > 0) = s(n > 0) ./ n(n > 0);
        if sum(q) > 0
            pt = o.p_min + (1 - 2 * o.p_min) * q / sum(q); p = pt / sum(pt);
        end
    end
    % ---- success-history memories: Delta-weighted Lehmer mean (F), mean (CR)
    if strcmp(o.param, 'shade') && ~isempty(sF)
        w = sw / sum(sw);
        MF(hk) = sum(w .* sF.^2) / sum(w .* sF); MCR(hk) = sum(w .* sCR);
        hk = mod(hk, o.H) + 1;
    end
    if decomp, znad = max(FX, [], 1); end
    [AX, AF] = archive_update(AX, AF, X, FX, o.NARCH);
    if mod(gen, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
    p_tr(end + 1, :) = p; %#ok<AGROW>
    if strcmp(o.param, 'shade')
        F_tr(end + 1) = mean(MF); CR_tr(end + 1) = mean(MCR); %#ok<AGROW>
    else
        F_tr(end + 1) = mean(Fn); CR_tr(end + 1) = mean(CRn); %#ok<AGROW>
    end
end
res = make_result(AX, AF, hist, t0, ev);
res.p_trace = p_tr; res.F_trace = F_tr(:); res.CR_trace = CR_tr(:);
end

function g = gte(F, w, z, znad)
% normalised Tchebycheff value of each row of F for weight w
span = znad - z; span(span <= 0) = 1;
g = max(w .* (F - z) ./ span, [], 2);
end


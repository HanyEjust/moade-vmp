function [f, assign, nrep, nun] = decode_keys(x, inst, const)
%DECODE_KEYS  Feasibility-preserving decoder of a 2N random-key vector (Algorithm 1).
%   [f, assign, nrep, nun] = decode_keys(x, inst, const)
%   x      : 1 x 2N vector in [0,1]; x(1:N) order keys, x(N+1:2N) host keys
%   const  : [a b eps]  (default [0.1 0.01 1e-6])
%   f      : [f1 f2 f3] = [power (W), resource imbalance, active hosts]
%   assign : N x 1 host index per VM (0 = unplaced)
%   nrep   : number of VMs moved by the repair; nun: unplaced VMs
if nargin < 3, const = [0.1 0.01 1e-6]; end
a = const(1); b = const(2); epsv = const(3);
N = inst.N; M = inst.M;
C = inst.C; R = inst.R; Pi = inst.Pi; Pm = inst.Pm; dc = inst.dc; dr = inst.dr;
[~, order] = sort(x(1:N));
sc = C; sr = R;
y = false(M, 1);
act = zeros(M, 1); na = 0;
nrep = 0; nun = 0;
assign = zeros(N, 1);
for k = 1:N
    v = order(k);
    h = ceil(M * x(N + v));
    if h < 1, h = 1; end
    if h > M, h = M; end
    if ~(sc(h) >= dc(v) && sr(h) >= dr(v))
        nrep = nrep + 1;
        best = 0;
        % tier 1: active host minimising |rc - rr| + a*rc
        if na > 0
            J = act(1:na);
            ok = sc(J) >= dc(v) & sr(J) >= dr(v);
            if any(ok)
                J = J(ok);
                rc = (sc(J) - dc(v)) ./ C(J); rr = (sr(J) - dr(v)) ./ R(J);
                [~, t] = min(abs(rc - rr) + a * rc);     % first minimum, as in Python
                best = J(t);
            end
        end
        % tier 2: inactive host minimising P_idle + b*(C - d)
        if best == 0
            ok = ~y & sc >= dc(v) & sr >= dr(v);
            if any(ok)
                J = find(ok);
                [~, t] = min(Pi(J) + b * (C(J) - dc(v)));
                best = J(t);
            end
        end
        if best == 0
            nun = nun + 1; assign(v) = 0;
            continue
        end
        h = best;
    end
    sc(h) = sc(h) - dc(v); sr(h) = sr(h) - dr(v);
    if ~y(h)
        y(h) = true; na = na + 1; act(na) = h;
    end
    assign(v) = h;
end
J = act(1:na);
u = (C(J) - sc(J)) ./ C(J);
s1 = sc(J) ./ C(J); s2 = sr(J) ./ R(J);
f = [sum(Pi(J) + (Pm(J) - Pi(J)) .* u), ...
     sum((abs(s1 - s2) + epsv) ./ (s1 + s2 + epsv)), ...
     na];
f = f + [1e6 1e6 1] * nun;
end

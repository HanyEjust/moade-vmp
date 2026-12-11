function assign = pabfd(inst)
%PABFD  Power-Aware Best-Fit Decreasing (Beloglazov et al., 2012).
%   VMs in decreasing CPU demand; each goes to the host (active or not) with
%   the smallest power increase that fits both CPU and RAM. 0 = unplaced.
N = inst.N; M = inst.M;
C = inst.C; R = inst.R; Pi = inst.Pi; Pm = inst.Pm; dc = inst.dc; dr = inst.dr;
if isfield(inst, 'pabfd_order') && ~isempty(inst.pabfd_order)
    order = inst.pabfd_order(:);  % exact tie order used by NumPy in the paper
else
    [~, order] = sort(-dc);       % stable: ties keep VM index order
end
sc = C; sr = R; y = false(M, 1);
assign = zeros(N, 1);
for k = 1:N
    v = order(k);
    ok = sc >= dc(v) & sr >= dr(v);
    if ~any(ok), continue; end
    J = find(ok);
    inc = (Pm(J) - Pi(J)) * dc(v) ./ C(J) + Pi(J) .* ~y(J);
    [~, t] = min(inc); best = J(t);
    assign(v) = best;
    sc(best) = sc(best) - dc(v); sr(best) = sr(best) - dr(v); y(best) = true;
end
end

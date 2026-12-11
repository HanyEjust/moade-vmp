function f = objectives_from_assign(assign, inst, epsv)
%OBJECTIVES_FROM_ASSIGN  [f1 f2 f3] of a complete VM-to-host assignment.
if nargin < 3, epsv = 1e-6; end
M = inst.M; C = inst.C; R = inst.R; Pi = inst.Pi; Pm = inst.Pm;
sc = C - accumarray(assign(:), inst.dc(:), [M 1]);
sr = R - accumarray(assign(:), inst.dr(:), [M 1]);
J = false(M, 1); J(assign) = true; J = find(J);
u = (C(J) - sc(J)) ./ C(J);
s1 = sc(J) ./ C(J); s2 = sr(J) ./ R(J);
f = [sum(Pi(J) + (Pm(J) - Pi(J)) .* u), sum((abs(s1 - s2) + epsv) ./ (s1 + s2 + epsv)), numel(J)];
end

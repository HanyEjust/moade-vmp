function x = poly_mutation(x, eta, pm)
%POLY_MUTATION  Polynomial mutation on [0,1] (Deb), rate pm (default 1/D).
D = numel(x);
if nargin < 2 || isempty(eta), eta = 20; end
if nargin < 3 || isempty(pm), pm = 1 / D; end
m = rand(1, D) < pm;
if ~any(m), return; end
u = rand(1, nnz(m)); y = x(m);
d1 = y; d2 = 1 - y;
dq = zeros(size(y));
lo = u < 0.5;
dq(lo)  = (2 * u(lo) + (1 - 2 * u(lo)) .* (1 - d1(lo)).^(eta + 1)).^(1 / (eta + 1)) - 1;
dq(~lo) = 1 - (2 * (1 - u(~lo)) + 2 * (u(~lo) - 0.5) .* (1 - d2(~lo)).^(eta + 1)).^(1 / (eta + 1));
x(m) = min(max(y + dq, 0), 1);
end

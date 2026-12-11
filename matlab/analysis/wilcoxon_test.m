function [W, p] = wilcoxon_test(a, b, method)
%WILCOXON_TEST  Two-sided Wilcoxon signed-rank test, toolbox-free.
%   method 'approx' : normal approximation with tie correction, zero differences
%                     dropped, no continuity correction (scipy method="approx")
%   method 'exact'  : exact null distribution (small samples without ties/zeros)
%   W is min(R+, R-), as reported by scipy.
if nargin < 3, method = 'approx'; end
d = a(:) - b(:); d = d(d ~= 0); n = numel(d);
if n == 0, W = 0; p = 1; return; end
[r, t] = tied_rank(abs(d));
rp = sum(r(d > 0)); rm = sum(r(d < 0)); W = min(rp, rm);
switch method
    case 'approx'
        mu = n * (n + 1) / 4;
        sd = sqrt(n * (n + 1) * (2 * n + 1) / 24 - sum(t.^3 - t) / 48);
        z = (W - mu) / sd;
        p = min(1, erfc(abs(z) / sqrt(2)));
    case 'exact'
        % number of subsets of {1..n} with each rank sum
        c = zeros(1, n * (n + 1) / 2 + 1); c(1) = 1;
        for k = 1:n
            c(k + 1:end) = c(k + 1:end) + c(1:end - k);
        end
        pr = c / 2^n;
        p = min(1, 2 * sum(pr(1:floor(W) + 1)));
    otherwise
        error('wilcoxon_test:method', 'approx | exact');
end
end

function [chi2, p, meanrank] = friedman_test(M)
%FRIEDMAN_TEST  Friedman test, toolbox-free (same statistic as scipy, tie-corrected).
%   M : k methods x n blocks (higher value = better).  meanrank: higher = better.
[k, n] = size(M);
R = zeros(k, n); ties = 0;
for j = 1:n
    [R(:, j), t] = tied_rank(M(:, j));
    ties = ties + sum(t.^3 - t);
end
Rs = sum(R, 2);
chi2 = 12 / (n * k * (k + 1)) * sum(Rs.^2) - 3 * n * (k + 1);
chi2 = chi2 / (1 - ties / (n * (k^3 - k)));
p = 1 - gammainc(chi2 / 2, (k - 1) / 2);      % chi-square upper tail, k-1 dof
meanrank = mean(R, 2);
end

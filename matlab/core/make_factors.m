function fac = make_factors(N, seed, K, sigma)
%MAKE_FACTORS  K x N log-normal CPU-demand factors with mean 1 (sigma = 0.2).
if nargin < 3, K = 200; end
if nargin < 4, sigma = 0.2; end
old = rng(); rng(seed, 'twister');
fac = exp(sigma * randn(K, N) - 0.5 * sigma^2);
rng(old);
end

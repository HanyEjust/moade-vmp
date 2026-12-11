function d = crowding_distance(F)
%CROWDING_DISTANCE  NSGA-II crowding distance of each row of F.
[n, m] = size(F);
if n <= 2, d = inf(n, 1); return; end
d = zeros(n, 1);
for k = 1:m
    [~, o] = sort(F(:, k));          % stable sort
    rg = F(o(end), k) - F(o(1), k);
    d(o(1)) = inf; d(o(end)) = inf;
    if rg <= 0, continue; end
    d(o(2:end-1)) = d(o(2:end-1)) + (F(o(3:end), k) - F(o(1:end-2), k)) / rg;
end
end

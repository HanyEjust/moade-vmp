function [AX, AF] = archive_update(AX, AF, X, F, cap)
%ARCHIVE_UPDATE  ND(A U P) without duplicate objective vectors, truncated to
%   cap members by decreasing crowding distance.
if nargin < 5, cap = 50; end
X2 = [AX; X]; F2 = [AF; F];
u = unique_rows(F2); X2 = X2(u, :); F2 = F2(u, :);
m = nd_mask(F2); X2 = X2(m, :); F2 = F2(m, :);
if size(F2, 1) > cap
    [~, keep] = sort(-crowding_distance(F2));
    keep = keep(1:cap);
    X2 = X2(keep, :); F2 = F2(keep, :);
end
AX = X2; AF = F2;
end

function idx = unique_rows(F)
% first occurrence of every distinct row (objectives rounded to 9 decimals)
[~, idx] = unique(round(F * 1e9) / 1e9, 'rows', 'first');
idx = sort(idx);
end

function hv = hv3d(P, ref)
%HV3D  Exact 3-D hypervolume (minimisation) by slicing along f3.
%   Points that do not strictly dominate ref are ignored. Default ref = [1.1 1.1 1.1].
if nargin < 2, ref = [1.1 1.1 1.1]; end
P = P(all(P < ref, 2), :);
hv = 0;
if isempty(P), return; end
[~, o] = sort(P(:, 3)); P = P(o, :);
n = size(P, 1);
for i = 1:n
    z0 = P(i, 3);
    if i < n, z1 = P(i + 1, 3); else, z1 = ref(3); end
    if z1 > z0
        S = P(1:i, 1:2);
        S = S(nd_mask(S), :);
        hv = hv + hv2d(S, ref(1:2)) * (z1 - z0);
    end
end
end

function a = hv2d(P, ref)
if isempty(P), a = 0; return; end
[~, o] = sort(P(:, 1)); P = P(o, :);
a = 0; by = ref(2);
for i = 1:size(P, 1)
    if P(i, 2) < by
        a = a + (ref(1) - P(i, 1)) * (by - P(i, 2));
        by = P(i, 2);
    end
end
end

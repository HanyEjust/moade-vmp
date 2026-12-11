function [hv, ig, lo, span] = group_metrics(fronts)
%GROUP_METRICS  HV and IGD of every front in a comparison group.
%   fronts : cell array of n_i x 3 objective matrices (one per method)
%   Objectives are min-max normalised over the union of the group; HV uses the
%   reference point (1.1,1.1,1.1); IGD uses the non-dominated union as reference.
U = vertcat(fronts{:});
lo = min(U, [], 1); hi = max(U, [], 1);
span = hi - lo; span(span <= 0) = 1;
k = numel(fronts); hv = zeros(1, k); ig = zeros(1, k);
nf = cell(1, k);
for i = 1:k, nf{i} = (fronts{i} - lo) ./ span; end
Un = vertcat(nf{:}); ref = Un(nd_mask(Un), :);
for i = 1:k
    hv(i) = hv3d(nf{i});
    ig(i) = igd_metric(nf{i}, ref);
end
end

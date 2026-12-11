function adj = holm_adjust(p)
%HOLM_ADJUST  Holm step-down adjusted p-values.
p = p(:)'; m = numel(p); [ps, o] = sort(p); adj = zeros(1, m); run = 0;
for k = 1:m
    run = max(run, min(1, (m - k + 1) * ps(k))); adj(o(k)) = run;
end
end

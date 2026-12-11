function out = perturb_eval(assign, inst, factors)
%PERTURB_EVAL  Overload exposure of a placement under CPU-demand perturbation.
%   factors : K x N multiplicative CPU factors (see make_factors)
%   out     : [mean fraction of active hosts overloaded, mean migrations needed,
%              fraction of scenarios with any overload, mean overloaded-host count]
%   Migrations: on each overloaded host the largest VMs are removed first until
%   the host fits again (same rule as robust.py).
dc = inst.dc(:)'; C = inst.C(:); M = inst.M;
K = size(factors, 1);
assign = assign(:)';
act = unique(assign); nact = numel(act);
frac = 0; mig = 0; anyol = 0; nolt = 0;
for k = 1:K
    d = dc .* factors(k, :);
    load_ = accumarray(assign', d', [M 1]);
    ol = act(load_(act) > C(act));
    nm = 0;
    for j = ol
        dem = sort(d(assign == j), 'descend');
        ex = load_(j) - C(j); t = 0;
        while ex > 0 && t < numel(dem)
            t = t + 1; ex = ex - dem(t); nm = nm + 1;
        end
    end
    frac = frac + numel(ol) / nact; mig = mig + nm; nolt = nolt + numel(ol);
    anyol = anyol + (~isempty(ol));
end
out = [frac / K, mig / K, anyol / K, nolt / K];
end

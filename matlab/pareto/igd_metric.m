function v = igd_metric(front, ref_front)
%IGD_METRIC  Inverted generational distance of front w.r.t. ref_front.
D = zeros(size(ref_front, 1), size(front, 1));
for k = 1:size(front, 2)
    D = D + (ref_front(:, k) - front(:, k)').^2;
end
v = mean(min(sqrt(D), [], 2));
end

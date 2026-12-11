function d = dominates(a, b)
%DOMINATES  true if a Pareto-dominates b (minimisation).
d = all(a <= b) && any(a < b);
end

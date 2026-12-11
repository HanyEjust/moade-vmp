function mask = nd_mask(F)
%ND_MASK  Logical mask of the non-dominated rows of F (minimisation).
n = size(F, 1);
mask = true(n, 1);
for i = 1:n
    dom = all(F <= F(i, :), 2) & any(F < F(i, :), 2);
    if any(dom), mask(i) = false; end
end
end

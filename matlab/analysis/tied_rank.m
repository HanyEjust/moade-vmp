function [r, tsize] = tied_rank(x)
%TIED_RANK  Average ranks (1 = smallest) and the sizes of tie groups.
x = x(:); n = numel(x);
[xs, o] = sort(x); r = zeros(n, 1); tsize = [];
i = 1;
while i <= n
    j = i;
    while j < n && xs(j + 1) == xs(i), j = j + 1; end
    r(o(i:j)) = (i + j) / 2;
    if j > i, tsize(end + 1) = j - i + 1; end %#ok<AGROW>
    i = j + 1;
end
end

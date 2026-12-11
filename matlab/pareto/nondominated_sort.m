function rank = nondominated_sort(F)
%NONDOMINATED_SORT  Front index of every row (0 = first front), fast ND sort.
n = size(F, 1);
S = false(n);
for i = 1:n
    S(i, :) = (all(F(i, :) <= F, 2) & any(F(i, :) < F, 2))';   % i dominates j
end
cnt = sum(S, 1)';             % how many dominate j
rank = -ones(n, 1); r = 0;
cur = find(cnt == 0);
while ~isempty(cur)
    rank(cur) = r;
    cnt = cnt - sum(S(cur, :), 1)';
    cnt(cur) = -1;
    cur = find(cnt == 0);
    r = r + 1;
end
end

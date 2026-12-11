function ok = test_against_python()
%TEST_AGAINST_PYTHON  Check the MATLAB port against values produced by the Python
%   code of the paper (tests/python_reference.mat, made by tools/export_reference.py).
%   Deterministic parts must agree: instance loading, decoder, PABFD, objectives,
%   overload/migration analysis, ND filter, ND sort, crowding, archive, HV, IGD.
setup_paths();
here = fileparts(mfilename('fullpath'));
S = load(fullfile(here, 'python_reference.mat'));
cases = S.cases; ok = true; tol = 1e-9;
names = fieldnames(cases);
for c = 1:numel(names)
    T = cases.(names{c}); N = double(T.N);
    s = find(moade_config().SCALES == N) - 1;
    inst = make_instance(N, 1000 * s);
    ok = check(sprintf('%s instance from export', names{c}), strcmp(inst.source, 'python-export'), ok);
    maxf = 0; maxa = 0;
    for i = 1:size(T.X, 1)
        [f, a] = decode_keys(T.X(i, :), inst);
        maxf = max(maxf, max(abs(f - T.F(i, :)) ./ max(1, abs(T.F(i, :)))));
        maxa = max(maxa, nnz(a(:)' ~= T.A(i, :)));
    end
    ok = check(sprintf('%s decoder objectives (max rel err %.1e)', names{c}, maxf), maxf < tol, ok);
    ok = check(sprintf('%s decoder assignments (%d mismatches)', names{c}, maxa), maxa == 0, ok);
    ap = pabfd(inst);
    ok = check(sprintf('%s PABFD assignment', names{c}), isequal(ap(:)', T.pabfd_A(:)'), ok);
    fp = objectives_from_assign(ap, inst);
    ok = check(sprintf('%s PABFD objectives', names{c}), max(abs(fp - T.pabfd_F) ./ abs(T.pabfd_F)) < tol, ok);
    rb = perturb_eval(ap, inst, T.fac);
    ok = check(sprintf('%s overload / migrations', names{c}), max(abs(rb - T.rob)) < 1e-12, ok);
end
P = S.pareto;
ok = check('nd_mask', isequal(nd_mask(P.P), logical(P.nd(:))), ok);
ok = check('nondominated_sort', isequal(nondominated_sort(P.P), P.rank(:)), ok);
cd = crowding_distance(P.P); cdr = P.cd(:);
ok = check('crowding distance', isequal(isinf(cd), isinf(cdr)) && max(abs(cd(~isinf(cd)) - cdr(~isinf(cdr)))) < 1e-12, ok);
[AX, AF] = archive_update([], [], P.Xp, P.P, 50);
ok = check('archive_update', isequal(size(AF), size(P.AF)) && max(abs(AF(:) - P.AF(:))) < 1e-9 && max(abs(AX(:) - P.AX(:))) < 1e-12, ok);
fr = P.fronts; if ~iscell(fr), fr = num2cell(fr, [2 3]); end
fr = cellfun(@(x) double(squeeze(x)), fr(:)', 'UniformOutput', false);
for k = 1:numel(fr), if size(fr{k}, 2) ~= 3, fr{k} = fr{k}'; end, end
[hv, ig] = group_metrics(fr);
ok = check(sprintf('HV  (max err %.1e)', max(abs(hv - P.hv(:)'))), max(abs(hv - P.hv(:)')) < 1e-12, ok);
ok = check(sprintf('IGD (max err %.1e)', max(abs(ig - P.igd(:)'))), max(abs(ig - P.igd(:)')) < 1e-12, ok);
if ok, fprintf('\nALL CHECKS PASSED\n'); else, fprintf('\nSOME CHECKS FAILED\n'); end
end

function ok = check(name, cond, ok)
if cond, fprintf('  [ok]   %s\n', name); else, fprintf('  [FAIL] %s\n', name); ok = false; end
end

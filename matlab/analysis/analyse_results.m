function S = analyse_results(subdir)
%ANALYSE_RESULTS  Tables and statistics of the main benchmark (Section 6).
%   S = analyse_results('grid')
%   * HV / IGD of every method, normalised per instance over its comparison group
%     (main comparison, ablation, decoder share);
%   * Friedman test and mean ranks, pooled over instances and blocked by scale;
%   * Wilcoxon signed-rank MO-ADE vs each method (pooled: normal approximation,
%     blocked: exact), Holm-adjusted; Nemenyi critical difference;
%   * front extremes, archive size, runtime, repair statistics, savings vs PABFD.
%   Writes results/summary_matlab.mat and CSV tables under results/tables/.
if nargin < 1, subdir = 'grid'; end
cfg = moade_config();
data = load_results(subdir);
if isempty(data), error('analyse_results:empty', 'no results in %s', fullfile(cfg.RESDIR, subdir)); end
Ns = unique([data.N]);
fprintf('%d instances, scales: %s\n', numel(data), mat2str(Ns));
groups = struct('name', {'main', 'ablation', 'decoder'}, 'm', {cfg.MAIN, cfg.ABL, cfg.DEC});
for g = 1:numel(groups)
    G = groups(g).m; k = numel(G);
    HV = nan(k, numel(data)); IG = HV; NN = [data.N];
    for i = 1:numel(data)
        fr = cellfun(@(m) get_method(data(i), m).F, G, 'UniformOutput', false);
        [HV(:, i), IG(:, i)] = group_metrics(fr);
    end
    T.methods = G; T.HV = HV; T.IGD = IG; T.N = NN;
    T.hv_mean = arrayfun(@(N) mean(HV(:, NN == N), 2), Ns, 'UniformOutput', false); T.hv_mean = [T.hv_mean{:}];
    T.hv_std  = arrayfun(@(N) std(HV(:, NN == N), 0, 2), Ns, 'UniformOutput', false); T.hv_std = [T.hv_std{:}];
    T.igd_mean = arrayfun(@(N) mean(IG(:, NN == N), 2), Ns, 'UniformOutput', false); T.igd_mean = [T.igd_mean{:}];
    T.stats = stats_block(HV, NN, Ns, G);
    S.(groups(g).name) = T;
    fprintf('\n== %s group: mean HV per scale ==\n%-11s', groups(g).name, 'N'); fprintf('%8d', Ns); fprintf('%9s\n', 'all');
    for a = 1:k
        fprintf('%-11s', G{a}); fprintf('%8.4f', T.hv_mean(a, :)); fprintf('%9.4f\n', mean(HV(a, :)));
    end
    st = T.stats;
    fprintf('Friedman pooled chi2=%.2f p=%.3g | blocked chi2=%.2f p=%.3g | Nemenyi CD=%.3f\n', ...
            st.fr_pooled, st.fr_blocked, st.cd);
    for a = 2:k
        fprintf('  MO-ADE vs %-10s wins %3d/%d  mean dHV %+.4f  p_Holm=%.3g  blocked %d/%d p_Holm=%.3g\n', G{a}, ...
                st.wins(a), size(HV, 2), st.mean_diff(a), st.p_holm(a), st.scale_wins(a), numel(Ns), st.pb_holm(a));
    end
    write_csv(fullfile(cfg.RESDIR, 'tables', sprintf('%s_hv.csv', groups(g).name)), G, Ns, T.hv_mean, T.hv_std);
end
% ---- raw objectives, archive size, runtime, repair, savings vs PABFD
for a = 1:numel(cfg.MAIN)
    m = cfg.MAIN{a};
    for b = 1:numel(Ns)
        idx = find([data.N] == Ns(b)); F = arrayfun(@(i) get_method(data(i), m).F, idx, 'UniformOutput', false);
        S.raw.minf1(a, b) = mean(cellfun(@(f) min(f(:, 1)), F));
        S.raw.minf2(a, b) = mean(cellfun(@(f) min(f(:, 2)), F));
        S.raw.minf3(a, b) = mean(cellfun(@(f) min(f(:, 3)), F));
        S.raw.size(a, b)  = mean(cellfun(@(f) size(f, 1), F));
        S.raw.time(a, b)  = mean(arrayfun(@(i) get_method(data(i), m).time, idx));
    end
end
S.raw.methods = cfg.MAIN; S.raw.N = Ns;
dom = 0; sp = []; ss = [];
for i = 1:numel(data)
    P = get_method(data(i), 'PABFD').F; A = get_method(data(i), 'MO-ADE').F;
    dom = dom + any(all(A <= P, 2) & any(A < P, 2));
    sp(end + 1) = 1 - min(A(:, 1)) / P(1); ss(end + 1) = 1 - min(A(:, 3)) / P(3); %#ok<AGROW>
end
S.vs_pabfd = struct('dominated', dom, 'n', numel(data), 'max_power_saving', max(sp), 'max_server_saving', max(ss));
fprintf('\nMO-ADE dominates PABFD in %d/%d instances; up to %.1f%% less power, %.1f%% fewer servers\n', ...
        dom, numel(data), 100 * max(sp), 100 * max(ss));
rep = arrayfun(@(i) get_method(data(i), 'MO-ADE').frac_repaired, 1:numel(data));
S.repair_frac = mean(rep);
if ~exist(cfg.RESDIR, 'dir'), mkdir(cfg.RESDIR); end
save(fullfile(cfg.RESDIR, 'summary_matlab.mat'), 'S', '-v7');
end

function st = stats_block(HV, NN, Ns, G)
k = numel(G);
[st.fr_pooled(1), st.fr_pooled(2), st.rank_pooled] = friedman_test(HV);
Mb = zeros(k, numel(Ns)); for b = 1:numel(Ns), Mb(:, b) = mean(HV(:, NN == Ns(b)), 2); end
[st.fr_blocked(1), st.fr_blocked(2), st.rank_blocked] = friedman_test(Mb);
q = [0 1.960 2.343 2.569 2.728 2.850 2.949 3.031 3.102 3.164];   % Nemenyi q_0.05
st.cd = q(k) * sqrt(k * (k + 1) / (6 * size(HV, 2)));
p = ones(1, k); pb = ones(1, k);
st.wins = zeros(1, k); st.mean_diff = zeros(1, k); st.scale_wins = zeros(1, k);
for a = 2:k
    d = HV(1, :) - HV(a, :);
    st.wins(a) = sum(d > 0); st.mean_diff(a) = mean(d); st.scale_wins(a) = sum(Mb(1, :) > Mb(a, :));
    [~, p(a)] = wilcoxon_test(HV(1, :), HV(a, :), 'approx');
    [~, pb(a)] = wilcoxon_test(Mb(1, :), Mb(a, :), 'exact');
end
st.p = p; st.pb = pb;
st.p_holm = [1 holm_adjust(p(2:end))]; st.pb_holm = [1 holm_adjust(pb(2:end))];
end

function write_csv(fn, G, Ns, mu, sd)
d = fileparts(fn); if ~exist(d, 'dir'), mkdir(d); end
fid = fopen(fn, 'w'); fprintf(fid, 'method'); fprintf(fid, ',N%d_mean,N%d_std', [Ns; Ns]); fprintf(fid, '\n');
for a = 1:numel(G)
    fprintf(fid, '%s', G{a}); fprintf(fid, ',%.6f,%.6f', [mu(a, :); sd(a, :)]); fprintf(fid, '\n');
end
fclose(fid);
end

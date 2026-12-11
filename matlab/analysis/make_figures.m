function make_figures(subdir)
%MAKE_FIGURES  Result figures of the paper from MATLAB results
%   (run analyse_results first). Saved as PNG (600 dpi) and PDF in figures/.
%   hvbar      mean HV per scale, main comparison           (Fig. 3)
%   savings    power / server savings of MO-ADE vs PABFD     (Fig. 4)
%   fronts     final archives on one instance                (Fig. 5)
%   ranks      mean Friedman ranks with Nemenyi CD           (Fig. 6)
%   convergence archive HV over generations                  (Fig. 7)
%   dynamics   strategy probability and F/CR memories        (Fig. 8)
%   ablation   HV change of each ablation variant            (Fig. 9)
%   runtime    wall-clock time per run vs N (log-log)        (Fig. 10)
if nargin < 1, subdir = 'grid'; end
cfg = moade_config();
if ~exist(cfg.FIGDIR, 'dir'), mkdir(cfg.FIGDIR); end
L = load(fullfile(cfg.RESDIR, 'summary_matlab.mat')); S = L.S;
data = load_results(subdir); Ns = S.main.N; Nu = unique(Ns);
col = lines(7); set(0, 'DefaultAxesFontSize', 9);

% ---- Fig. 3: HV per scale
f = figure('Visible', 'off', 'Position', [0 0 760 300]);
bar(S.main.hv_mean'); set(gca, 'XTickLabel', arrayfun(@num2str, Nu, 'UniformOutput', false));
xlabel('Number of VMs N'); ylabel('Mean normalised HV'); legend(S.main.methods, 'Location', 'eastoutside'); grid on;
save_fig(f, cfg, 'Figure3_hvbar');

% ---- Fig. 4: savings vs PABFD
sp = zeros(1, numel(Nu)); ss = sp;
for b = 1:numel(Nu)
    idx = find([data.N] == Nu(b));
    sp(b) = mean(arrayfun(@(i) 100 * (1 - min(get_method(data(i), 'MO-ADE').F(:, 1)) / get_method(data(i), 'PABFD').F(1)), idx));
    ss(b) = mean(arrayfun(@(i) 100 * (1 - min(get_method(data(i), 'MO-ADE').F(:, 3)) / get_method(data(i), 'PABFD').F(3)), idx));
end
f = figure('Visible', 'off', 'Position', [0 0 560 280]);
plot(Nu, sp, '-o', 'Color', col(1, :), 'LineWidth', 1.4); hold on;
plot(Nu, ss, '-s', 'Color', col(2, :), 'LineWidth', 1.4);
xlabel('Number of VMs N'); ylabel('Saving vs PABFD (%)'); legend({'Power', 'Active servers'}, 'Location', 'best'); grid on;
save_fig(f, cfg, 'Figure4_savings');

% ---- Fig. 5: fronts on the largest instance, run 0
i0 = find([data.N] == max(Nu) & [data.r] == 0, 1);
f = figure('Visible', 'off', 'Position', [0 0 760 300]);
mk = {'o', 's', '^', 'd', 'v', 'p'};
pairs = [1 2; 1 3]; lab = {'Power f_1 (W)', 'Imbalance f_2', 'Active servers f_3'};
for q = 1:2
    subplot(1, 2, q); hold on;
    for a = 1:numel(cfg.MAIN)
        F = get_method(data(i0), cfg.MAIN{a}).F;
        plot(F(:, pairs(q, 1)), F(:, pairs(q, 2)), mk{a}, 'Color', col(a, :), 'MarkerSize', 4);
    end
    xlabel(lab{pairs(q, 1)}); ylabel(lab{pairs(q, 2)}); grid on;
end
legend(cfg.MAIN, 'Location', 'best'); save_fig(f, cfg, 'Figure5_fronts');

% ---- Fig. 6: mean ranks (k + 1 - rank so that 1 = best) with CD bar
rk = numel(cfg.MAIN) + 1 - S.main.stats.rank_pooled(:)';
[rk, o] = sort(rk);
f = figure('Visible', 'off', 'Position', [0 0 560 240]);
barh(rk); set(gca, 'YTick', 1:numel(o), 'YTickLabel', S.main.methods(o)); hold on;
plot([rk(1), rk(1) + S.main.stats.cd], [0.4 0.4], 'k-', 'LineWidth', 3);
xlabel(sprintf('Mean Friedman rank (1 = best), CD = %.3f', S.main.stats.cd)); grid on;
save_fig(f, cfg, 'Figure6_cd');

% ---- Fig. 7: convergence (archive HV per snapshot, mean over runs) at three scales
pick = Nu(unique(round(linspace(1, numel(Nu), min(3, numel(Nu))))));
f = figure('Visible', 'off', 'Position', [0 0 900 260]);
for q = 1:numel(pick)
    subplot(1, numel(pick), q); hold on;
    idx = find([data.N] == pick(q));
    for a = 1:5
        H = [];
        for i = idx
            fr = cellfun(@(m) get_method(data(i), m).F, cfg.MAIN, 'UniformOutput', false);
            U = vertcat(fr{:}); lo = min(U); sp_ = max(U) - lo; sp_(sp_ <= 0) = 1;
            h = cellfun(@(F) hv3d(min(max((F - lo) ./ sp_, -1), 10)), get_method(data(i), cfg.MAIN{a}).hist);
            H = [H; h(:)']; %#ok<AGROW>
        end
        plot(0:5:5 * (size(H, 2) - 1), mean(H, 1), 'Color', col(a, :), 'LineWidth', 1.3);
    end
    title(sprintf('N = %d', pick(q))); xlabel('Generation'); ylabel('Archive HV'); grid on;
end
legend(cfg.MAIN(1:5), 'Location', 'southeast'); save_fig(f, cfg, 'Figure7_convergence');

% ---- Fig. 8: dynamics of MO-ADE (strategy probability, F / CR memories)
idx = find([data.N] == max(Nu)); P = []; MFt = []; MCt = [];
for i = idx
    r = get_method(data(i), 'MO-ADE'); P = [P, r.p_trace(:, 1)]; MFt = [MFt, r.F_trace]; MCt = [MCt, r.CR_trace]; %#ok<AGROW>
end
f = figure('Visible', 'off', 'Position', [0 0 760 260]);
subplot(1, 2, 1); plot(0:size(P, 1) - 1, mean(P, 2), 'LineWidth', 1.4); hold on;
plot(0:size(P, 1) - 1, 1 - mean(P, 2), 'LineWidth', 1.4); ylim([0 1]);
xlabel('Generation'); ylabel('Selection probability'); legend({'rand/1', 'current-to-pbest/1'}); grid on;
subplot(1, 2, 2); plot(0:size(MFt, 1) - 1, mean(MFt, 2), 'LineWidth', 1.4); hold on;
plot(0:size(MCt, 1) - 1, mean(MCt, 2), 'LineWidth', 1.4); ylim([0 1]);
xlabel('Generation'); ylabel('Mean memory value'); legend({'M_F', 'M_{CR}'}); grid on;
save_fig(f, cfg, 'Figure8_dynamics');

% ---- Fig. 9: ablation, mean HV difference to MO-ADE
A = S.ablation; dv = mean(A.HV(2:end, :) - A.HV(1, :), 2);
f = figure('Visible', 'off', 'Position', [0 0 560 260]);
barh(dv); set(gca, 'YTick', 1:numel(dv), 'YTickLabel', A.methods(2:end));
xlabel('Mean HV change vs full MO-ADE'); grid on; save_fig(f, cfg, 'Figure9_ablation');

% ---- Fig. 10: runtime
f = figure('Visible', 'off', 'Position', [0 0 560 280]);
loglog(Nu, S.raw.time(1:5, :)', '-o', 'LineWidth', 1.2);
c = polyfit(log(Nu), log(S.raw.time(1, :)), 1);
xlabel('Number of VMs N'); ylabel('Seconds per run');
title(sprintf('MO-ADE slope %.2f', c(1))); legend(cfg.MAIN(1:5), 'Location', 'northwest'); grid on;
save_fig(f, cfg, 'Figure10_runtime');
fprintf('figures written to %s\n', cfg.FIGDIR);
end

function save_fig(f, cfg, name)
print(f, fullfile(cfg.FIGDIR, [name '.png']), '-dpng', '-r600');
print(f, fullfile(cfg.FIGDIR, [name '.pdf']), '-dpdf');
close(f);
end

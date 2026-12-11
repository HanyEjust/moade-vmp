%DEMO_MOADE  Quick start: MO-ADE, MOEA/D-DE and PABFD on one paper instance.
%   >> cd matlab; demo_moade
setup_paths();
N = 400; r = 0; s = 2;                 % scale index 2 -> N = 400, seed = 2000
inst = make_instance(N, 1000 * s + r);
fprintf('instance N=%d, M=%d hosts (%s)\n', inst.N, inst.M, inst.source);

a = pabfd(inst); fp = objectives_from_assign(a, inst);
fprintf('PABFD : power %.1f W, imbalance %.3f, %d active servers\n', fp);

rng(1, 'twister'); ev = Evaluator(inst); A = moade(ev);
rng(2, 'twister'); ev2 = Evaluator(inst); B = moead_de(ev2);
fprintf('MO-ADE: %d archive members, min power %.1f W, min servers %d (%d decoder calls, %.1f s)\n', ...
        size(A.F, 1), min(A.F(:, 1)), min(A.F(:, 3)), A.nevals, A.time);
fprintf('MOEA/D: %d archive members, min power %.1f W, min servers %d\n', size(B.F, 1), min(B.F(:, 1)), min(B.F(:, 3)));

[hv, ig] = group_metrics({A.F, B.F, fp});
fprintf('HV  : MO-ADE %.4f | MOEA/D %.4f | PABFD %.4f\n', hv);
fprintf('IGD : MO-ADE %.4f | MOEA/D %.4f | PABFD %.4f\n', ig);

figure; plot3(A.F(:, 1), A.F(:, 2), A.F(:, 3), 'o', B.F(:, 1), B.F(:, 2), B.F(:, 3), 's', ...
              fp(1), fp(2), fp(3), 'kp', 'MarkerSize', 6);
xlabel('Power (W)'); ylabel('Imbalance'); zlabel('Active servers'); grid on;
legend({'MO-ADE', 'MOEA/D-DE', 'PABFD'}); title(sprintf('Final archives, N = %d', N));

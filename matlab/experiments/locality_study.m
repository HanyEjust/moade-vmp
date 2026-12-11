function T = locality_study(Ns, trials)
%LOCALITY_STUDY  Locality of the 2N random-key encoding under the decoder:
%   share of VM-to-host assignments that change when k keys are perturbed.
if nargin < 1, Ns = [200 1000 2000]; end
if nargin < 2, trials = 200; end
T = {};
for N = Ns
    inst = make_instance(N, 90000 + N); rng(N, 'twister');
    for seg = {'host', 'order'}
        for k = [1 10 100]
            for sigma = [0.01 0.1]
                ch = zeros(trials, 1); df1 = ch; df3 = ch;
                for t = 1:trials
                    x = rand(1, 2 * N); [f0, a0] = decode_keys(x, inst);
                    idx = randperm(N, min(k, N)) + strcmp(seg{1}, 'host') * N;
                    y = x; y(idx) = min(max(y(idx) + sigma * randn(1, numel(idx)), 0), 1);
                    [f1, a1] = decode_keys(y, inst);
                    ch(t) = mean(a0 ~= a1); df1(t) = abs(f1(1) - f0(1)) / f0(1); df3(t) = abs(f1(3) - f0(3));
                end
                T(end + 1, :) = {N, seg{1}, k, sigma, mean(ch), mean(df1), mean(df3)}; %#ok<AGROW>
                fprintf('N=%-5d %-5s k=%-3d sigma=%.2f changed=%.4f dP=%.5f dPM=%.3f\n', N, seg{1}, k, sigma, ...
                        mean(ch), mean(df1), mean(df3));
            end
        end
    end
    ch = zeros(trials, 1);
    for t = 1:trials
        [~, a0] = decode_keys(rand(1, 2 * N), inst); [~, a1] = decode_keys(rand(1, 2 * N), inst);
        ch(t) = mean(a0 ~= a1);
    end
    fprintf('N=%-5d two independent random vectors: changed=%.4f\n', N, mean(ch));
end
end

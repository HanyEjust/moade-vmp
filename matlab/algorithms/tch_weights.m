function W = tch_weights(n)
%TCH_WEIGHTS  40 weight vectors: simplex lattice H = 7 (36 vectors) plus the 4
%   interior Dirichlet(1,1,1) vectors drawn by the Python code with seed 12345
%   (copied here so both implementations use identical subproblems).
H = 7; W = [];
for i = 0:H
    for j = 0:H - i
        W = [W; i / H, j / H, (H - i - j) / H]; %#ok<AGROW>
    end
end
extra = [0.03336110633684025, 0.11686589157597224, 0.8497730020871875;
         0.18582700216448858, 0.22688913690144327, 0.5872838609340681;
         0.4110937611111902,  0.05634565161558046, 0.5325605872732292;
         0.33638534227608746, 0.02858190666514474, 0.6350327510587678];
W = [W; extra];
if n > size(W, 1)
    error('tch_weights:n', 'at most %d weight vectors are defined', size(W, 1));
end
W = W(1:n, :);
end

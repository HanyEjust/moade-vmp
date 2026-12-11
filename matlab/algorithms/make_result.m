function res = make_result(AX, AF, hist, t0, ev)
%MAKE_RESULT  Common output struct of every optimiser.
res.X = AX; res.F = AF; res.hist = hist; res.time = toc(t0);
res.nevals = ev.nevals;
res.frac_repaired = ev.n_repaired_solutions / ev.nevals;
res.mean_reassigned = ev.sum_reassigned / ev.nevals;
res.unplaced = ev.n_unplaced;
end

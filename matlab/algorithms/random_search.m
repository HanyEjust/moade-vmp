function res = random_search(ev, varargin)
%RANDOM_SEARCH  RK-Random: the same budget of uniformly random key vectors
%   passed through the same decoder and archive (isolates the decoder's share).
cfg = moade_config();
o = struct('NP', cfg.NP, 'G', cfg.G, 'NARCH', cfg.NARCH, 'SNAP', cfg.SNAP);
o = parse_opts(o, varargin{:});
t0 = tic; AX = []; AF = []; hist = {};
for g = 0:o.G
    X = rand(o.NP, ev.D); F = ev.batch(X);
    [AX, AF] = archive_update(AX, AF, X, F, o.NARCH);
    if mod(g, o.SNAP) == 0, hist{end + 1} = AF; end %#ok<AGROW>
end
res = make_result(AX, AF, hist, t0, ev);
end

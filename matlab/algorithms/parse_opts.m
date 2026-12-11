function o = parse_opts(o, varargin)
%PARSE_OPTS  Overwrite fields of default struct o with name/value pairs.
if mod(numel(varargin), 2) ~= 0, error('parse_opts:pairs', 'name/value pairs expected'); end
for k = 1:2:numel(varargin)
    name = varargin{k};
    if ~isfield(o, name), error('parse_opts:name', 'unknown option "%s"', name); end
    o.(name) = varargin{k + 1};
end
end

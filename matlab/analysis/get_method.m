function r = get_method(o, name)
%GET_METHOD  Result struct of method "name" in one loaded instance.
k = find(strcmp(o.names, name), 1);
if isempty(k), error('get_method:name', 'method %s not in this instance', name); end
r = o.res{k};
end

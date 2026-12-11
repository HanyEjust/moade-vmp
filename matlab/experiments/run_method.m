function res = run_method(name, ev)
%RUN_METHOD  Dispatch a method name of the paper to its implementation.
switch name
    case 'MO-ADE',     res = moade(ev);
    case 'MODE',       res = mode_de(ev);
    case 'NSGA-II',    res = nsga2(ev);
    case 'MOEA/D',     res = moead_de(ev);
    case 'MOGWO',      res = mogwo(ev);
    case 'RK-Random',  res = random_search(ev);
    case 'w/o-PA',     res = moade(ev, 'param', 'fixed');
    case 'w/o-SS',     res = moade(ev, 'strat', 'fixed');
    case 'jDE-PA',     res = moade(ev, 'param', 'jde');
    case 'Pareto-acc', res = moade(ev, 'accept', 'pareto');
    otherwise, error('run_method:name', 'unknown method %s', name);
end
end

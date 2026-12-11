function cfg = moade_config()
%MOADE_CONFIG  Shared settings of the MO-ADE study (same values as the Python code).
cfg.NP        = 40;     % population size
cfg.G         = 60;     % generations  -> 40 + 60*40 = 2,440 decoder calls
cfg.NARCH     = 50;     % external archive size
cfg.SNAP      = 5;      % archive snapshot every 5 generations
cfg.CONST     = [0.1 0.01 1e-6];   % repair tie-break a, idle-tier b, epsilon in f2
cfg.PENALTY   = 1e6;    % per unplaced VM
cfg.SCALES    = [100 200 400 600 800 1000 1200 1500 1800 2000];
cfg.RUNS      = 30;
% server classes: units, CPU (MIPS), RAM (GB), P_idle (W), P_max (W)
cfg.CLASSES   = [200 1860  8 117 250;
                 200 2660 16 135 300;
                 100 3200 32 160 380];
cfg.METHODS   = {'MO-ADE','MODE','NSGA-II','MOEA/D','MOGWO','RK-Random', ...
                 'w/o-PA','w/o-SS','jDE-PA','Pareto-acc'};
cfg.MAIN      = {'MO-ADE','MOEA/D','NSGA-II','MOGWO','MODE','PABFD'};
cfg.ABL       = {'MO-ADE','w/o-PA','w/o-SS','jDE-PA','Pareto-acc','MODE'};
cfg.DEC       = {'MO-ADE','RK-Random','PABFD'};
here = fileparts(fileparts(mfilename('fullpath')));
cfg.ROOT      = here;                                   % .../matlab
cfg.INSTDIR   = fullfile(here, 'instances');            % exported Python instances
cfg.RESDIR    = fullfile(here, 'results');              % MATLAB results
cfg.FIGDIR    = fullfile(here, 'figures');              % MATLAB figures
end

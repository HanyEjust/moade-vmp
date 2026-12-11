function setup_paths()
%SETUP_PATHS  Add every folder of the MATLAB port to the path.
%   Run once per session from the matlab/ folder:  >> setup_paths
here = fileparts(mfilename('fullpath'));
addpath(here);
for d = {'core', 'pareto', 'algorithms', 'experiments', 'analysis', 'tests'}
    addpath(fullfile(here, d{1}));
end
end

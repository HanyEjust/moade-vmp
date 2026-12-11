classdef Evaluator < handle
    %EVALUATOR  Counts decoder calls and repair statistics for one run.
    %   ev = Evaluator(inst, const);  f = ev.eval(x);  F = ev.batch(X);
    %   [f, assign] = ev.eval(x)   also returns the VM-to-host assignment.
    properties
        inst
        const = [0.1 0.01 1e-6]
        N
        M
        D
        nevals = 0
        n_repaired_solutions = 0
        sum_reassigned = 0
        n_unplaced = 0
    end
    methods
        function obj = Evaluator(inst, const)
            obj.inst = inst;
            if nargin > 1 && ~isempty(const), obj.const = const; end
            obj.N = inst.N; obj.M = inst.M; obj.D = 2 * inst.N;
        end
        function [f, assign] = eval(obj, x)
            [f, assign, nrep, nun] = decode_keys(x, obj.inst, obj.const);
            obj.nevals = obj.nevals + 1;
            obj.n_repaired_solutions = obj.n_repaired_solutions + (nrep > 0);
            obj.sum_reassigned = obj.sum_reassigned + nrep;
            obj.n_unplaced = obj.n_unplaced + nun;
        end
        function F = batch(obj, X)
            F = zeros(size(X, 1), 3);
            for i = 1:size(X, 1)
                F(i, :) = obj.eval(X(i, :));
            end
        end
    end
end

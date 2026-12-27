function M = aa_mandate(D, maxWeight, limits)
% linear constraints of a mandate: long-only, fully invested, weights up to
% maxWeight and, in limits, rows {groups or assets, min, max}

    N = D.N;
    if nargin < 3, limits = cell(0,3); end

    A = zeros(0,N); b = zeros(0,1); rowNames = {};
    for k = 1:size(limits,1)
        members = limits{k,1};
        lo = limits{k,2};
        hi = limits{k,3};
        g = double(ismember(D.groups,members) | ismember(D.names,members));
        label = strjoin(members,' + ');
        if isfinite(lo)
            A = [A; -g]; b = [b; -lo];
            rowNames{end+1,1} = sprintf('%s >= %.0f%%',label,100*lo);
        end
        if isfinite(hi)
            A = [A; g]; b = [b; hi];
            rowNames{end+1,1} = sprintf('%s <= %.0f%%',label,100*hi);
        end
    end

    M.A = A;
    M.b = b;
    M.rowNames = rowNames;
    M.Aeq = ones(1,N);
    M.beq = 1;
    M.lb = zeros(N,1);
    M.ub = maxWeight*ones(N,1);
end

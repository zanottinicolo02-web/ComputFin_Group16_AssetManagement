function [w, objValue] = aa_riskBudget(Sigma, M, budget)
% risk budgeting: risk contributions as close as possible to budget

    N = size(Sigma,1);
    vol = sqrt(diag(Sigma));
    rrc = @(w) w.*(Sigma*w)/(w'*Sigma*w);
    scale = 0.01;                         % keeps the first steps of sqp short
    obj = @(w) scale*sum((rrc(w)-budget).^2);

    % the problem is not convex and fmincon can stop with an asset at zero:
    % start from inverse vol, equal weight and each asset at its cap
    wIV = (1./vol)/sum(1./vol);
    starts = [wIV, ones(N,1)/N, zeros(N)];
    for i = 1:N
        w0 = wIV; w0(i) = 0;
        w0 = (1-M.ub(i))*w0/sum(w0);
        w0(i) = M.ub(i);
        starts(:,2+i) = w0;
    end

    opts = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
        'ConstraintTolerance',1e-10,'OptimalityTolerance',1e-10, ...
        'StepTolerance',1e-12,'MaxIterations',2000,'MaxFunctionEvaluations',50000);
    objValue = Inf;
    for j = 1:size(starts,2)
        [x,fval,flag] = fmincon(obj, starts(:,j), M.A, M.b, M.Aeq, M.beq, ...
            M.lb, M.ub, [], opts);
        if flag > 0 && fval/scale < objValue
            w = x;
            objValue = fval/scale;
        end
        if objValue < 1e-12, break; end   % budgets matched
    end
    if isinf(objValue), error('Risk budgeting did not converge.'); end
end

function [w, ES] = aa_minES(R, alpha, M)
% minimum historical ES (Rockafellar-Uryasev), mandate inside the LP
% variables: weights, VaR level, excess loss of each day

    [T,N] = size(R);
    m = size(M.A,1);
    f = [zeros(N,1); 1; ones(T,1)/((1-alpha)*T)];
    A = [-R, -ones(T,1), -eye(T); M.A, zeros(m,1+T)];
    b = [zeros(T,1); M.b];
    Aeq = [M.Aeq, zeros(1,1+T)];
    lb = [M.lb; -Inf; zeros(T,1)];
    ub = [M.ub; Inf(1+T,1)];

    opts = optimoptions('linprog','Display','none');
    [x,ES,flag] = linprog(f,A,b,Aeq,M.beq,lb,ub,opts);
    if flag <= 0, error('Minimum ES: linprog did not converge.'); end
    w = x(1:N);
end

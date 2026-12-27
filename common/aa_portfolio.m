function p = aa_portfolio(D, mu, Sigma, M)
% Portfolio object with annual moments and the constraints in M

    p = Portfolio('AssetList',D.names);
    p = setAssetMoments(p,mu,Sigma);
    p = setDefaultConstraints(p);
    p = setBounds(p,M.lb,M.ub);
    if ~isempty(M.A)
        p = setInequality(p,M.A,M.b);
    end
    qopts = optimoptions('quadprog','Display','off','ConstraintTolerance',1e-9, ...
        'OptimalityTolerance',1e-9,'MaxIterations',1000);
    p = setSolver(p,'quadprog',qopts);
end

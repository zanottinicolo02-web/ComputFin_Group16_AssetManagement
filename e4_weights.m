function w = e4_weights(rule, Rhist, dHist, D, par)
% weights of one Exercise 4 rule from the returns up to the formation date

    N = D.N;
    T = size(Rhist,1);
    w = ones(N,1)/N;
    if T < par.minObs || strcmp(rule,'EW'), return; end

    Rwin = Rhist(max(1,T-21*par.covMonths+1):T,:);
    Sigma = cov(Rwin)*252;
    vol = sqrt(diag(Sigma));

    switch rule
        case 'RPMOM'            % risk budgets proportional to the momentum rank
            budget = ones(N,1)/N;
            mom = aa_momentum(Rhist, dHist, D.dates(1), par.momMonths, 1);
            if ~isempty(mom)
                [~,order] = sort(mom);
                budget(order) = (1:N)'/sum(1:N);
            end
            w = aa_riskBudget(Sigma, par.M, budget);

        case 'ERC'
            w = aa_riskBudget(Sigma, par.M, ones(N,1)/N);

        case 'IV'
            w = (1./vol)/sum(1./vol);

        case 'MINVAR'
            w = estimateFrontierLimits(aa_portfolio(D, zeros(N,1), Sigma, par.M), 'Min');

        case 'MDP'
            w = estimateMaxSharpeRatio(aa_portfolio(D, vol, Sigma, par.M));

        case 'MINES'
            w = aa_minES(Rwin, 0.95, par.M);

        case 'MSHRINK'          % max Sharpe, 3-year means shrunk by half
            m = mean(Rhist(max(1,T-21*36+1):T,:),1)'*252;
            w = estimateMaxSharpeRatio(aa_portfolio(D, 0.5*m + 0.5*mean(m), Sigma, par.M));

        case 'TOPN'             % best 3 assets over 6 months
            mom = aa_momentum(Rhist, dHist, D.dates(1), 6, 0);
            if isempty(mom), return; end
            [~,order] = sort(mom,'descend');
            w = zeros(N,1);
            w(order(1:3)) = 1/3;

        case 'TREND'            % assets with the 20-day average above the 100-day one
            P = cumprod(1+Rhist,1);
            ratio = mean(P(T-19:T,:),1)./mean(P(T-99:T,:),1);
            [~,order] = sort(ratio,'descend');
            n = max(3,sum(ratio > 1));      % at least 3, because of the 35% cap
            w = zeros(N,1);
            w(order(1:n)) = 1/n;
    end
end

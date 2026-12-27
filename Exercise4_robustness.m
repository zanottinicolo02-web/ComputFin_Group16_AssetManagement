% Exercise 4 - Robustness: other rules, estimation windows, costs
% Group 16, version C

clear; close all; clc;
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root,'common'));

cfg = aa_config();
D = aa_loadData(cfg);
yrs = year(D.retDates);

par.M = aa_mandate(D, 0.35);
par.covMonths = 12;
par.momMonths = 12;
par.minObs = 126;

%% Other rules, same dates, costs and cap
rules = {'RPMOM','ERC','IV','EW','MINVAR','MDP','MINES','MSHRINK','TOPN','TREND'};
K = numel(rules);
net = zeros(size(D.R,1),K);
turnover = zeros(K,1);
for j = 1:K
    bt = aa_backtest(D, @(R,d) e4_weights(rules{j},R,d,D,par), 10, 0.35);
    net(:,j) = bt.net;
    turnover(j) = bt.annualTurnover;
    if j == 1, base = bt; end
end
Rules = aa_perfTable(net, rules, cfg);
P1 = aa_perfTable(net(yrs<=2016,:), rules, cfg);
P2 = aa_perfTable(net(yrs>=2017,:), rules, cfg);
Rules.Turnover = turnover;
Rules.Sharpe1016 = P1.Sharpe;
Rules.Sharpe1723 = P2.Sharpe;
fprintf('Rules, 2010-2023 net of costs\n');
disp(sortrows(Rules,'Calmar','descend'));

%% Covariance and momentum windows (months)
covGrid = [6 12 24];
momGrid = [6 9 12];
CAGR = zeros(3); Sharpe = zeros(3); MaxDD = zeros(3); Calmar = zeros(3);
for a = 1:3
    for c = 1:3
        p = par;
        p.covMonths = covGrid(a);
        p.momMonths = momGrid(c);
        bt = aa_backtest(D, @(R,d) e4_weights('RPMOM',R,d,D,p), 10, 0.35);
        m = computePerformanceMetrics(bt.net, cfg.periodsPerYear, cfg.rf);
        CAGR(a,c) = m.AnnReturn;
        Sharpe(a,c) = m.Sharpe;
        MaxDD(a,c) = m.MaxDrawdown;
        Calmar(a,c) = m.Calmar;
    end
end
rowN = {'cov6','cov12','cov24'};
colN = {'mom6','mom9','mom12'};
fprintf('CAGR (%%)\n');         disp(array2table(100*CAGR, 'RowNames',rowN, 'VariableNames',colN));
fprintf('Sharpe\n');           disp(array2table(Sharpe, 'RowNames',rowN, 'VariableNames',colN));
fprintf('Max drawdown (%%)\n'); disp(array2table(100*MaxDD, 'RowNames',rowN, 'VariableNames',colN));
fprintf('Calmar\n');           disp(array2table(Calmar, 'RowNames',rowN, 'VariableNames',colN));

%% Transaction costs
costs = [0 10 20 50];
netCosts = base.gross - base.dailyTurnover*costs/1e4;
Costs = aa_perfTable(netCosts, {'0 bps','10 bps','20 bps','50 bps'}, cfg);
fprintf('Transaction costs\n'); disp(Costs);

save(fullfile(cfg.workDir,'Exercise4_robustness.mat'), 'Rules','CAGR','Sharpe','MaxDD', ...
    'Calmar','covGrid','momGrid','Costs');

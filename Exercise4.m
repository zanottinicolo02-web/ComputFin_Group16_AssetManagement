% Exercise 4 - Risk parity with momentum-ranked risk budgets
% Group 16, version C
%
% At each month end: covariance of the last 12 months, 12-month momentum
% with a lag of one month, risk budgets proportional to the momentum rank
% (10/55 to the best asset, 1/55 to the worst). Long-only, max 35%, costs
% 10 bps x turnover.
% Equal weight for the first 6 months, equal risk budgets until the
% momentum can be computed.

clear; close all; clc;
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root,'common'));

cfg = aa_config();
D = aa_loadData(cfg);
N = D.N;

par.M = aa_mandate(D, 0.35);
par.covMonths = 12;
par.momMonths = 12;
par.minObs = 126;
costBps = 10;

%% Backtest
rules  = {'RPMOM','ERC','IV','EW'};
labels = {'RP momentum','ERC','Inverse vol','Equal weight'};
K = numel(rules);
BT = cell(K,1);
net = zeros(size(D.R,1),K); gross = net;
turnover = zeros(K,1); effN = turnover; maxW = turnover;
for j = 1:K
    BT{j} = aa_backtest(D, @(R,d) e4_weights(rules{j},R,d,D,par), costBps, 0.35);
    net(:,j) = BT{j}.net;
    gross(:,j) = BT{j}.gross;
    turnover(j) = BT{j}.annualTurnover;
    effN(j) = mean(1./sum(BT{j}.weights.^2,1));
    maxW(j) = mean(max(BT{j}.weights,[],1));
end
S = BT{1};

%% Performance 2010-2023
PerfNet = aa_perfTable(net, labels, cfg);
PerfNet.Turnover = turnover;
PerfNet.AvgEffN = effN;
PerfNet.AvgMaxW = maxW;
PerfGross = aa_perfTable(gross, labels, cfg);
fprintf('Performance 2010-2023, net of costs\n'); disp(PerfNet);
fprintf('Gross of costs\n'); disp(PerfGross);

%% Sub-periods and calendar years
yrs = year(D.retDates);
Perf1016 = aa_perfTable(net(yrs<=2016,:), labels, cfg);
Perf1723 = aa_perfTable(net(yrs>=2017,:), labels, cfg);
fprintf('Net performance 2010-2016\n'); disp(Perf1016);
fprintf('Net performance 2017-2023\n'); disp(Perf1723);

uy = unique(yrs);
yearly = zeros(numel(uy),K);
for y = 1:numel(uy)
    yearly(y,:) = prod(1+net(yrs==uy(y),:),1) - 1;
end
fprintf('Calendar-year net returns (%%)\n');
disp(array2table(round(100*yearly,2), 'RowNames',cellstr(num2str(uy)), 'VariableNames',labels));

%% Allocation of the strategy
expo = D.Gmat*S.weights;
contr = 252*D.Gmat*[mean(S.held.*D.R,1)' mean(BT{4}.held.*D.R,1)'];
fprintf('Average group weights and contributions to the yearly return (%%)\n');
disp(array2table(round(100*[mean(expo,2) contr],2), 'RowNames',D.groupNames, ...
    'VariableNames',{'Weight','Contribution','ContributionEW'}));

weightYear = zeros(numel(uy),4);         % by year and group
contrYear = zeros(numel(uy),4);
for y = 1:numel(uy)
    d = yrs == uy(y);
    weightYear(y,:) = mean(S.held(d,:),1)*D.Gmat';
    contrYear(y,:) = sum(S.held(d,:).*D.R(d,:),1)*D.Gmat';
end
groupVars = matlab.lang.makeValidName(D.groupNames);
fprintf('Average weights by year (%%)\n');
disp(array2table(round(100*weightYear,1), 'RowNames',cellstr(num2str(uy)), 'VariableNames',groupVars));
fprintf('Contributions by year (%%)\n');
disp(array2table(round(100*contrYear,2), 'RowNames',cellstr(num2str(uy)), 'VariableNames',groupVars));

show = datetime([2020 2020 2021 2023],[1 3 12 11],[31 31 30 30]);
[~,k] = ismember(show, S.formationDates);
for j = 1:3
    fprintf('%s, group weights (%%)\n', labels{j});
    disp(array2table(round(100*D.Gmat*BT{j}.weights(:,k),1), 'RowNames',D.groupNames, ...
        'VariableNames',cellstr(datestr(show,'dd/mm/yyyy'))'));
end

eq = 100*expo(1,S.formationDates > D.dates(par.minObs));
fprintf('Decisions with an asset at 35%%: %d of %d, equity between %.1f%% and %.1f%%\n', ...
    sum(max(S.weights,[],1) > 0.35-1e-6), size(S.weights,2), min(eq), max(eq));
d = S.net - BT{2}.net;
fprintf('Net return over ERC: %.2f%% a year, t-stat %.2f\n\n', ...
    25200*mean(d), mean(d)/std(d)*sqrt(numel(d)));

fig = figure('Position',[100 100 900 340]);
subplot(1,2,1);
area(S.effectiveDates, 100*expo'); ylim([0 100]); grid on;
xlim(S.effectiveDates([1 end])); ylabel('Weight (%)');
legend(D.groupNames, 'Location','northoutside', 'NumColumns',2);
subplot(1,2,2);
bar(uy, 100*contrYear, 'stacked'); grid on; ylabel('Contribution (%)');
legend(D.groupNames, 'Location','northoutside', 'NumColumns',2);
saveFigure(fig, cfg, 'E4_allocation');

% last decision: budgets and risk contributions obtained
last = D.retDates <= S.formationDates(end);
mom = aa_momentum(D.R(last,:), D.retDates(last), D.dates(1), par.momMonths, 1);
[~,order] = sort(mom);
rk = zeros(N,1);
rk(order) = 1:N;
Rlast = D.R(last,:);
SigmaLast = cov(Rlast(end-251:end,:));
w = S.weights(:,end);
fprintf('Decision of %s\n', datestr(S.formationDates(end),'dd/mm/yyyy'));
rrc = w.*(SigmaLast*w)/(w'*SigmaLast*w);
disp(array2table(round([100*mom rk 100*rk/55 100*rrc 100*w],2), 'RowNames',D.names, ...
    'VariableNames',{'Momentum','Rank','Budget','RiskShare','Weight'}));

plotDates = [D.dates(1); D.retDates];
for j = 1:K
    [mdd,peak,trough] = aa_worstDrawdown(net(:,j), plotDates);
    fprintf('%s: drawdown %.2f%% from %s to %s\n', labels{j}, 100*mdd, ...
        datestr(peak,'dd/mm/yyyy'), datestr(trough,'dd/mm/yyyy'));
end
covid = D.retDates > datetime(2020,2,19) & D.retDates <= datetime(2020,3,18);
fprintf('19/02/2020 - 18/03/2020:%s\n', sprintf('  %.1f%%', 100*(prod(1+net(covid,:),1)-1)));

wealth = cumprod([ones(1,K); 1+net],1);
fprintf('Distance from the peak at the end of 2023: %.1f%%\n', ...
    100*(wealth(end,1)/max(wealth(:,1))-1));
fig = figure('Position',[100 100 800 500]);
subplot(2,1,1);
h = plot(plotDates, 100*wealth, 'LineWidth',1.1); grid on; ylabel('Wealth, net of costs');
set(h(1),'LineWidth',2.2);
xlim(plotDates([1 end]));
legend(labels, 'Location','northoutside', 'Orientation','horizontal');
subplot(2,1,2);
h = plot(plotDates, 100*(wealth./cummax(wealth,1)-1), 'LineWidth',1.1); grid on;
set(h(1),'LineWidth',2.2);
ylabel('Drawdown (%)'); xlim(plotDates([1 end]));
saveFigure(fig, cfg, 'E4_backtest');

%% Output
aa_writeDynamicWeights(cfg, D, S);
save(fullfile(cfg.workDir,'Exercise4_results.mat'), 'BT','par','rules','labels','PerfNet', ...
    'PerfGross','Perf1016','Perf1723','yearly','uy','expo','contr','weightYear','contrYear');

function saveFigure(fig, cfg, name)
    if isprop(fig,'Theme'), fig.Theme = 'light'; end   % MATLAB can be in dark mode
    set(fig,'Color','w');
    exportgraphics(fig,fullfile(cfg.figDir,[name '.png']),'Resolution',300);
end

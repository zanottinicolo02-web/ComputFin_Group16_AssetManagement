% Exercise 4d - Hidden period 02/01/2024 - 30/10/2026
% Group 16, version C
%
% Same strategy and parameters of Exercise4.m, run on the longer sample.

clear; close all; clc;
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root,'common'));

cfg = aa_config();
D = aa_loadData(cfg);

%% Hidden prices after the in-sample ones
H = readtable(fullfile(cfg.dataDir,'Exam_Asset_Prices_HiddenOOS.xlsx'),'PreserveVariableNames',true);
hDates = H{:,1};
if ~isdatetime(hDates), hDates = datetime(hDates); end
[~,loc] = ismember(D.names,H.Properties.VariableNames);
hPrices = H{:,loc};

lastDay = D.dates(end);
if any(hDates == lastDay)               % same level on the last common day
    hPrices = hPrices.*(D.prices(end,:)./hPrices(hDates==lastDay,:));
end
new = hDates > lastDay;
firstRet = hPrices(find(new,1),:)./D.prices(end,:) - 1;
if any(abs(firstRet) > 0.10)
    error('The hidden prices do not continue the in-sample ones, check the file.');
end
D.dates  = [D.dates; hDates(new)];
D.prices = [D.prices; hPrices(new,:)];
D.R = D.prices(2:end,:)./D.prices(1:end-1,:) - 1;
D.retDates = D.dates(2:end);

%% Backtest
par.M = aa_mandate(D, 0.35);
par.covMonths = 12;
par.momMonths = 12;
par.minObs = 126;
S  = aa_backtest(D, @(R,d) e4_weights('RPMOM',R,d,D,par), 10, 0.35);
EW = aa_backtest(D, @(R,d) e4_weights('EW',R,d,D,par), 10, 0.35);

% the 2010-2023 weights must be the ones already submitted
old = load(fullfile(cfg.workDir,'Exercise4_results.mat'),'BT');
W0 = old.BT{1}.weights;
fprintf('Max difference with the submitted weights: %.1e\n', ...
    max(max(abs(S.weights(:,1:size(W0,2)) - W0))));

oos = D.retDates > lastDay;
Perf = aa_perfTable([S.net(oos) EW.net(oos)], {'RP momentum','Equal weight'}, cfg);
fprintf('Hidden period, net of costs\n'); disp(Perf);

wealth = cumprod([ones(1,2); 1+[S.net(oos) EW.net(oos)]],1);
fig = figure('Position',[100 100 800 330]);
plot([lastDay; D.retDates(oos)], 100*wealth, 'LineWidth',1.4); grid on;
legend('RP momentum','Equal weight','Location','northwest'); ylabel('Wealth, net of costs');
saveFigure(fig, cfg, 'E4_OOS');

%% Output
aa_writeDynamicWeights(cfg, D, S);
save(fullfile(cfg.workDir,'Exercise4_OOS.mat'), 'S','EW','Perf');

function saveFigure(fig, cfg, name)
    if isprop(fig,'Theme'), fig.Theme = 'light'; end   % MATLAB can be in dark mode
    set(fig,'Color','w');
    exportgraphics(fig,fullfile(cfg.figDir,[name '.png']),'Resolution',300);
end

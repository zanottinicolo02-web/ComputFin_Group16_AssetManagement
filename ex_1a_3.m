% Exercise 1a - Classical Opportunity Set
clear; close all; clc;

excel_file = "Exam_Asset_Prices.xlsx";
figDir = pwd; 

TBL = readtable(excel_file, 'PreserveVariableNames', true);
dates = TBL{:, 1};
if ~isdatetime(dates), dates = datetime(dates); end
assets = string(TBL.Properties.VariableNames(2:end));
prices = TBL{:, 2:end};

[dates, sort_idx] = sort(dates);
prices = prices(sort_idx, :);

valid  = ~any(ismissing(prices), 2);
dates  = dates(valid);
prices = prices(valid, :);



% Grouping of data
%assets = string(Data.Properties.VariableNames);
groups = strings(size(assets));
groups(startsWith(assets, "Equity_"))    = "Equity";
groups(startsWith(assets, "GovBond_"))   = "Government Bonds";
groups(startsWith(assets, "Credit_"))    = "Credit";
groups(startsWith(assets, "RealAsset_")) = "Real Assets";
group_names = ["Equity", "Government Bonds", "Credit", "Real Assets"];

% Daily simple returns on full series before splitting (assigned to ending date)
returns = diff(prices) ./ prices(1:end-1, :);
dates_ret = dates(2:end);

% Estimation Period & Evaluation Period
starttime = datetime("2010-01-04 00:00:00");
endtime   = datetime("2019-12-30 00:00:00");

idx_train = (dates_ret >= starttime) & (dates_ret <= endtime);
idx_test  = dates_ret > endtime;

returns_train = returns(idx_train, :);
returns_test  = returns(idx_test, :);
dates_train   = dates_ret(idx_train);
dates_test    = dates_ret(idx_test);

% Annualized parameters (252 trading days)
mu   = mean(returns_train, 1, "omitnan")' * 252;
cov_ = cov(returns_train, "omitrows") * 252;

%% 1a - Classical opportunity set (fully invested, long-only, max 30% per asset)
rf  = 0.0;
n   = size(prices, 2);
lb  = zeros(n, 1);
ub  = 0.30 * ones(n, 1);
Aeq = ones(1, n);
beq = 1.0;
w0  = ones(n, 1) / n;

opts = optimoptions("fmincon", ...
    "Algorithm", "sqp", ...
    "Display", "off", ...
    "TolFun", 1e-10, ...
    "TolX", 1e-10);

port_vol = @(w) sqrt(max(w' * cov_ * w, 0));

[w_gmv, ~]    = fmincon(port_vol, w0, [], [], Aeq, beq, lb, ub, [], opts);
[w_sharpe, ~] = fmincon(@(w) local_neg_sharpe(w, mu, cov_, rf), w0, [], [], Aeq, beq, lb, ub, [], opts);

E1_GMV_BASE       = w_gmv;
E1_MAXSHARPE_BASE = w_sharpe;

[f1a_vol, f1a_ret] = efficient_frontier(mu, cov_, [], [], Aeq, beq, lb, ub, w0, opts, 50);

%% Reports & Diagnostics
W      = [w_gmv, w_sharpe];
ids    = {'E1_GMV_BASE', 'E1_MAXSHARPE_BASE'};
labels = {'GMV_Base', 'MaxSharpe_Base'};

tol = 1e-6;
for p = 1:2
    cap = find(W(:, p) > ub - tol);
    fprintf('%s, at the cap: %s\n', labels{p}, strjoin(cellstr(assets(cap)), ', '));
end

mu_ann = mean(returns_train, 1) * 252;
Sigma_daily = cov(returns_train);

fprintf('\nReturn of individual assets (ann.)\n');
disp(array2table(mu_ann.', 'RowNames', assets, 'VariableNames', {'ExpReturn_ann'}));

fprintf('\nCorrelation matrix\n');
corrMat = corr(returns_train);
disp(array2table(corrMat, 'RowNames', assets, 'VariableNames', assets));

fprintf('\nVariance of assets (ann.)\n');
Sigma_ann = 252 * Sigma_daily;
var_ann   = diag(Sigma_ann);
disp(array2table(var_ann, 'RowNames', assets, 'VariableNames', {'Variance_ann'}));

fprintf('\nWeights (%%)\n');
disp(array2table(round(100*W, 2), 'RowNames', cellstr(assets), 'VariableNames', labels));

Diag = diagnostics(W, labels, groups, group_names, mu, cov_, rf);
fprintf('Construction-Period Diagnostics\n');
disp(Diag);

%% Evaluation Period Performance
rEval     = returns_test * W;
wealth    = cumprod([ones(1, 2); 1 + rEval], 1);
plotDates = [dates_train(end); dates_test];

Perf = perfTable(wealth, rEval, labels, rf);
fprintf('Evaluation-Period Performance (CAGR-based Sharpe, rf = 0)\n');
disp(Perf);

%% Figures
% 1. Efficient Frontier
fig = figure('Position', [100 100 750 420]);
plot(100*f1a_vol, 100*f1a_ret, 'LineWidth', 1.8); hold on;
plot(100*Diag.AnnVol, 100*Diag.ExpReturn, 'o', 'MarkerSize', 7, 'MarkerFaceColor', 'auto');
text(100*Diag.AnnVol + 0.2, 100*Diag.ExpReturn, labels, 'FontSize', 9, 'Interpreter', 'none');
xlabel('Annual Volatility (%)'); ylabel('Expected Annual Return (%)');
title('1a: Efficient Frontier (Max 30% per Asset)'); grid on;

%% ----------------------- Functions ----------------------- %%

function val = local_neg_sharpe(w, mu, cov_, rf)
    vol = sqrt(max(w' * cov_ * w, 0));
    if vol < 1e-12
        val = 1e9;
    else
        val = -((w' * mu - rf) / vol);
    end
end

function [f_vol, f_ret] = efficient_frontier(mu, cov_, A, b, Aeq, beq, lb, ub, w0, opts, n_pts)
    port_vol = @(w) sqrt(max(w' * cov_ * w, 0));
    [w_min, ~] = fmincon(port_vol, w0, A, b, Aeq, beq, lb, ub, [], opts);
    [w_max, ~] = fmincon(@(w) -(w'*mu), w0, A, b, Aeq, beq, lb, ub, [], opts);

    target_returns = linspace(w_min'*mu, w_max'*mu, n_pts);
    f_vol = zeros(size(target_returns));
    f_ret = zeros(size(target_returns));

    for k = 1:n_pts
        Aeq_k = [Aeq; mu'];
        beq_k = [beq; target_returns(k)];
        [w_k, ~] = fmincon(port_vol, w0, A, b, Aeq_k, beq_k, lb, ub, [], opts);
        f_vol(k) = port_vol(w_k);
        f_ret(k) = w_k' * mu;
    end
end

function S = diagnostics(W, labels, groups, group_names, mu, cov_, rf)
    vol = sqrt(max(diag(cov_), 0));
    ExpReturn = W' * mu;
    AnnVol    = sqrt(max(sum(W .* (cov_ * W), 1), 0))';
    Sharpe    = (ExpReturn - rf) ./ max(AnnVol, 1e-12);
    MaxWeight = max(W, [], 1)';
    HHI       = sum(W.^2, 1)';
    EffN      = 1 ./ max(HHI, 1e-12);
    DivRatio  = (W' * vol) ./ max(AnnVol, 1e-12);

    S = table(ExpReturn, AnnVol, Sharpe, MaxWeight, HHI, EffN, DivRatio, 'RowNames', labels);
    for g = 1:numel(group_names)
        idx_g = groups == group_names(g);
        S.(matlab.lang.makeValidName(char(group_names(g)))) = sum(W(idx_g, :), 1)';
    end
end

function P = perfTable(wealth, rEval, labels, rf)
    nP = size(wealth, 2);
    CAGR        = zeros(nP, 1);
    AnnVol      = zeros(nP, 1);
    Sharpe      = zeros(nP, 1);
    MaxDrawdown = zeros(nP, 1);
    Calmar      = zeros(nP, 1);

    T = (size(wealth, 1) - 1) / 252;
    for p = 1:nP
        w_vec = wealth(:, p);
        CAGR(p)   = (w_vec(end) / w_vec(1))^(1 / T) - 1;
        AnnVol(p) = std(rEval(:, p), 0, "omitnan") * sqrt(252);
        Sharpe(p) = (CAGR(p) - rf) / max(AnnVol(p), 1e-12);
        running_peak   = cummax(w_vec);
        drawdown_vect  = (running_peak - w_vec) ./ running_peak;
        MaxDrawdown(p) = max(drawdown_vect);
        Calmar(p)      = CAGR(p) / max(abs(MaxDrawdown(p)), 1e-12);
    end
    P = table(CAGR, AnnVol, Sharpe, MaxDrawdown, Calmar, 'RowNames', labels);
end

function saveFigure(fig, figDir, name)
    if isprop(fig, 'Theme'), fig.Theme = 'light'; end
    set(fig, 'Color', 'w');
    exportgraphics(fig, fullfile(figDir, [name '.png']), 'Resolution', 300);
end
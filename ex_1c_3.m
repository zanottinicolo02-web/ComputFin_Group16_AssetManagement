% Exercise 1c - Bootstrap-Resampled Allocation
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

rf = 0.0;
n  = size(prices, 2);

%% 1b mandate (same as 1b)
equity_idx   = startsWith(assets, "Equity_");
gov_idx      = startsWith(assets, "GovBond_");
credit_b_idx = startsWith(assets, "Credit_B");
real_idx     = startsWith(assets, "RealAsset_");

Aeq = ones(1, n);
beq = 1.0;
w0  = ones(n, 1) / n;
lb  = zeros(n, 1);
ub  = 0.25 * ones(n, 1);

A = [
    -double(equity_idx);    % Equity >= 30%
     double(equity_idx);    % Equity <= 55%
    -double(gov_idx);       % GovBonds >= 20%
     double(credit_b_idx);  % Credit_B <= 15%
    -double(real_idx);      % RealAssets >= 10%
     double(real_idx)       % RealAssets <= 30%
];
b = [-0.30; 0.55; -0.20; 0.15; -0.10; 0.30];
mand_names = {'Equity >= 30%', 'Equity <= 55%', 'GovBonds >= 20%', ...
              'Credit_B <= 15%', 'RealAssets >= 10%', 'RealAssets <= 30%'};

opts = optimoptions("fmincon", ...
    "Algorithm", "sqp", ...
    "Display", "off", ...
    "TolFun", 1e-10, ...
    "TolX", 1e-10);

% Classical constrained Max Sharpe (reference for comparison)
[w_mand, ~] = fmincon(@(w) local_neg_sharpe(w, mu, cov_, rf), w0, A, b, Aeq, beq, lb, ub, [], opts);

%% 1c - Bootstrap-resampled Max Sharpe (100 draws, rng(2026,'twister'))
rng(2026, 'twister');
B = 100;
T_train = size(returns_train, 1);
W_boot = zeros(B, n);
exitflags = zeros(B, 1);

for b_idx = 1:B
    boot_rows = randi(T_train, T_train, 1);
    R_boot = returns_train(boot_rows, :);
    mu_boot  = mean(R_boot, 1, "omitnan")' * 252;
    cov_boot = cov(R_boot, "omitrows") * 252;

    [w_b, ~, ef_b] = fmincon(@(w) local_neg_sharpe(w, mu_boot, cov_boot, rf), ...
                             w0, A, b, Aeq, beq, lb, ub, [], opts);
    W_boot(b_idx, :) = w_b';
    exitflags(b_idx) = ef_b;
end

w_resampled = mean(W_boot, 1)';
w_resampled = w_resampled / sum(w_resampled);
E1_MAXSHARPE_RESAMPLED = w_resampled;

fprintf('Bootstrap exitflags >= 1: %d / %d\n', sum(exitflags >= 1), B);

%% Reports & Diagnostics (comparison vs. 1b mandate)
W      = [w_mand, w_resampled];
ids    = {'E1_MAXSHARPE_MANDATE', 'E1_MAXSHARPE_RESAMPLED'};
labels = {'MaxSharpe_Mandate', 'MaxSharpe_Resampled'};

tol = 1e-6;
for p = 1:2
    cap = find(W(:, p) > ub - tol);
    fprintf('%s, at the cap: %s\n', labels{p}, strjoin(cellstr(assets(cap)), ', '));
end

fprintf('\nWeights (%%)\n');
disp(array2table(round(100*W, 2), 'RowNames', cellstr(assets), 'VariableNames', labels));

slack = b - A * W;
fprintf('Distance from mandate limits (%%, 0 = binding)\n');
disp(array2table(round(100*slack, 2), 'RowNames', mand_names, 'VariableNames', labels));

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

%% ----------------------- Functions ----------------------- %%

function val = local_neg_sharpe(w, mu, cov_, rf)
    vol = sqrt(max(w' * cov_ * w, 0));
    if vol < 1e-12
        val = 1e9;
    else
        val = -((w' * mu - rf) / vol);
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
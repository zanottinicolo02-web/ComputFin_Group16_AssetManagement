% Exercise 2b - Black-Litterman Confidence Experiment (c_3 = 0.25)
clear; close all; clc;

excel_file_prices            = "Exam_Asset_Prices.xlsx";
excel_file_reference_weights = "BL_Reference_Weights_C.xlsx";
figDir = pwd; 

TBL = readtable(excel_file_prices, 'PreserveVariableNames', true);
dates = TBL{:, 1};
if ~isdatetime(dates), dates = datetime(dates); end
assets = string(TBL.Properties.VariableNames(2:end));
prices = TBL{:, 2:end};

[dates, sort_idx] = sort(dates);
prices = prices(sort_idx, :);

valid  = ~any(ismissing(prices), 2);
dates  = dates(valid);
prices = prices(valid, :);

groups = strings(size(assets));
groups(startsWith(assets, "Equity_"))    = "Equity";
groups(startsWith(assets, "GovBond_"))   = "Government Bonds";
groups(startsWith(assets, "Credit_"))    = "Credit";
groups(startsWith(assets, "RealAsset_")) = "Real Assets";
group_names = ["Equity", "Government Bonds", "Credit", "Real Assets"];

%% Reference weights
w_ref_tbl = readtable(excel_file_reference_weights);
w_ref = w_ref_tbl{:, 2};

%% Daily simple returns on full series before splitting (assigned to ending date)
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

%% Equilibrium prior (pi)
n     = size(prices, 2);
T     = size(returns_train, 1);
tau   = 1 / T;
Sigma = cov(returns_train, "omitrows") * 252;

mrp          = 0.05;
r_f          = 0.0;
mkt_variance = w_ref' * Sigma * w_ref;
lambd        = (mrp - r_f) / mkt_variance;
pi_vec       = lambd * Sigma * w_ref;

%% Views (P, Q) and Higher Confidence in View 3 (c = [1; 1; 0.25])
P = zeros(3, n);
Q = [0.04; 0.01; 0.005];
view_names = {'RealAsset_B = 4.0%', 'Equity_B - Equity_A = 1.0%', 'Credit_A - Credit_B = 0.5%'};

P(1, strcmp(assets, 'RealAsset_B')) = 1.0;
P(2, strcmp(assets, 'Equity_B'))    = 1.0;  P(2, strcmp(assets, 'Equity_A')) = -1.0;
P(3, strcmp(assets, 'Credit_A'))    = 1.0;  P(3, strcmp(assets, 'Credit_B')) = -1.0;

c = [1; 1; 0.25];
Omega = diag(diag(tau * (P * Sigma * P')) .* c);

% Black-Litterman Posterior
posterior_exp      = pi_vec + (tau * Sigma * P') * ((P * tau * Sigma * P' + Omega) \ (Q - P * pi_vec));
M                  = inv(inv(tau * Sigma) + P' * inv(Omega) * P);
posterior_pred_cov = Sigma + M;
posterior_pred_cov = 0.5 * (posterior_pred_cov + posterior_pred_cov');

%% Mandate & Optimization (E2_BL_HIGHCONF)
is_equity = double(groups == "Equity");
is_credit = double(groups == "Credit");

Aeq = ones(1, n);
beq = 1.0;
A   = [ is_equity;
       -is_equity;
        is_credit];
b   = [0.60; -0.30; 0.30];
mand_names = {'Equity <= 60%', 'Equity >= 30%', 'Credit <= 30%'};

lb = zeros(n, 1);
ub = 0.25 * ones(n, 1);
w0 = w_ref;

opts = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp', ...
                    'OptimalityTolerance', 1e-10, 'ConstraintTolerance', 1e-10);

neg_sharpe = @(w) -((w' * posterior_exp - r_f) / sqrt(max(w' * posterior_pred_cov * w, 1e-12)));
[w_opt, ~] = fmincon(neg_sharpe, w0, A, b, Aeq, beq, lb, ub, [], opts);
E2_BL_HIGHCONF = w_opt;

%% Reports & Diagnostics
W      = [w_ref, w_opt];
ids    = {'REF_WEIGHTS', 'E2_BL_HIGHCONF'};
labels = {'Ref_Weights', 'BL_HighConf'};

tol = 1e-6;
cap = find(w_opt > ub - tol);
fprintf('BL_HighConf, at the cap: %s\n', strjoin(cellstr(assets(cap)), ', '));

fprintf('\nPosterior Expected Returns vs. Equilibrium Prior (%%)\n');
disp(array2table(round(100*[pi_vec, posterior_exp, posterior_exp - pi_vec], 3), ...
    'RowNames', cellstr(assets), 'VariableNames', {'Prior_pi', 'Posterior_mu', 'Diff'}));

fprintf('Weights and Active Weights (%%)\n');
disp(array2table(round(100*[w_ref, w_opt, w_opt - w_ref], 2), ...
    'RowNames', cellstr(assets), 'VariableNames', {'Ref_Weights', 'BL_HighConf', 'Active_Weight'}));

slack = b - A * w_opt;
fprintf('Distance from mandate limits (%%, 0 = binding)\n');
disp(array2table(round(100*slack, 2), 'RowNames', mand_names, 'VariableNames', {'BL_HighConf'}));

Views = array2table(round(100*[P*pi_vec, Q, P*posterior_exp], 3), ...
    'RowNames', view_names, 'VariableNames', {'Prior_Ppi', 'View_Q', 'Posterior_Pmu'});
fprintf('Black-Litterman Views vs. Prior and Posterior (%%)\n');
disp(Views);

Diag = diagnostics(W, labels, groups, group_names, posterior_exp, posterior_pred_cov, r_f);
fprintf('Construction-Period Diagnostics (Posterior mu & predictive Sigma)\n');
disp(Diag);

%% Evaluation Period Performance
rEval     = returns_test * W;
wealth    = cumprod([ones(1, 2); 1 + rEval], 1);
plotDates = [dates_train(end); dates_test];

Perf = perfTable(wealth, rEval, labels, r_f);
fprintf('Evaluation-Period Performance (CAGR-based Sharpe, rf = 0)\n');
disp(Perf);



%% ----------------------- Functions ----------------------- %%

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
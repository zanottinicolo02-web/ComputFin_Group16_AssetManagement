%% 1. Load data from Excel
excel_file_weights = 'BL_Reference_Weights_C.xlsx';
df2 = readtable(excel_file_weights);
w_ref = df2{:, 2}; % Reference weights

excel_file_prices = 'Exam_Asset_Prices.xlsx';
df = readtable(excel_file_prices, 'VariableNamingRule', 'preserve');

dates = datetime(df{:, 1});
starttime = datetime(2010, 1, 4, 0, 0, 0);
endtime   = datetime(2019, 12, 30, 0, 0, 0);

start_idx = find(dates == starttime, 1);
end_idx   = find(dates == endtime, 1);

df_training_data = df(start_idx:end_idx, :);
asset_cols = df_training_data.Properties.VariableNames(2:end);
n = length(asset_cols);

prices = df_training_data{:, 2:end};

%% 2. Daily returns, annualized parameters, and equilibrium prior (pi)
returns = diff(prices) ./ prices(1:end-1, :);
T = size(returns, 1); % Number of daily return observations in the estimation period
tau = 1 / T;

Sigma = cov(returns) * 252; % Annualized covariance matrix

% Market risk premium = 5%, r_f = 0
mrp = 0.05;
r_f = 0.0;
mkt_variance = w_ref' * Sigma * w_ref;
lambd = mrp / mkt_variance;

pi_vec = lambd * Sigma * w_ref; % Equilibrium excess returns (Black-Litterman prior)

%% 3. View matrix (P), view vector (Q), and uncertainty (Omega)
P = zeros(3, n);
% Views: (1) RealAsset_B = 4.0%, (2) Equity_B - Equity_A = 1.0%, (3) Credit_A - Credit_B = 0.5%
Q = [0.04; 0.01; 0.005];

idx_RealAsset_B = find(strcmp(asset_cols, 'RealAsset_B'));
idx_Equity_B    = find(strcmp(asset_cols, 'Equity_B'));
idx_Equity_A    = find(strcmp(asset_cols, 'Equity_A'));
idx_Credit_A    = find(strcmp(asset_cols, 'Credit_A'));
idx_Credit_B    = find(strcmp(asset_cols, 'Credit_B'));

P(1, idx_RealAsset_B) = 1.0;
P(2, idx_Equity_B)    = 1.0;  P(2, idx_Equity_A) = -1.0;
P(3, idx_Credit_A)    = 1.0;  P(3, idx_Credit_B) = -1.0;

% Omega_kk = c_k * tau * (p_k * Sigma * p_k'), baseline c = [1, 1, 1]
c = [1; 1; 1];

c_scenarios   = {[1; 1; 1],    [1; 1; 0.25]};

Omega = diag(diag(tau * (P * Sigma * P')) .* c);
%% 4–6. Run both BASE (c_3 = 1) and HIGHCONF (c_3 = 0.25)
portfolio_ids = {'E2_BL_BASE', 'E2_BL_HIGHCONF'};
c_scenarios   = {[1; 1; 1],    [1; 1; 0.25]};

% Identify all Equity and Credit assets based on column names
is_equity = contains(asset_cols, 'Equity');
is_credit = contains(asset_cols, 'Credit');

% Mandate constraints (same for both portfolios)
Aeq = ones(1, n);
beq = 1;
A = [double(is_equity);
    -double(is_equity);
     double(is_credit)];
b = [0.60; -0.30; 0.30];
lb = zeros(n, 1);
ub = 0.25 * ones(n, 1);
w0 = w_ref;

options = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp', ...
                       'OptimalityTolerance', 1e-10, 'ConstraintTolerance', 1e-10);

% Loop over both scenarios
for s = 1:length(portfolio_ids)
    pid = portfolio_ids{s};
    c   = c_scenarios{s};

    % Omega and Black-Litterman Posterior
    Omega = diag(diag(tau * (P * Sigma * P')) .* c);
    posterior_exp = pi_vec + (tau * Sigma * P') * ((P * tau * Sigma * P' + Omega) \ (Q - P * pi_vec));
    M = inv(inv(tau * Sigma) + P' * inv(Omega) * P);
    posterior_pred_cov = Sigma + M;
    posterior_pred_cov = 0.5 * (posterior_pred_cov + posterior_pred_cov');

    % Optimize Maximum Sharpe BL Portfolio
    neg_sharpe = @(w) -((w' * posterior_exp - r_f) / sqrt(w' * posterior_pred_cov * w));
    [w_opt, neg_sr] = fmincon(neg_sharpe, w0, A, b, Aeq, beq, lb, ub, [], options);

    % Metrics & 2b extras
    port_ret       = w_opt' * posterior_exp;
    port_vol       = sqrt(w_opt' * posterior_pred_cov * w_opt);
    port_sharpe    = -neg_sr;
    post_views     = P * posterior_exp;
    active_weights = w_opt - w_ref;

    % Print results
    fprintf('\n===================================================\n');
    fprintf('=== Portfolio ID: %s (c = [%.2f, %.2f, %.2f]) ===\n', pid, c(1), c(2), c(3));
    fprintf('Expected Return (BL):   %.4f%%\n', port_ret * 100);
    fprintf('Volatility (BL Pred):   %.4f%%\n', port_vol * 100);
    fprintf('Sharpe Ratio (rf=0):    %.4f\n\n', port_sharpe);

    fprintf('Asset           | Post Exp Ret |  Port Weight |  Ref Weight | Active Weight\n');
    for i = 1:n
        fprintf('%-15s |    %6.2f%%   |    %6.2f%%   |   %6.2f%%   |    %+6.2f%%\n', ...
                asset_cols{i}, posterior_exp(i)*100, w_opt(i)*100, ...
                w_ref(i)*100, active_weights(i)*100);
    end

    fprintf('\n--- Posterior View Values (P * mu_post) ---\n');
    for k = 1:3
        fprintf('View %d: Q = %6.3f%% | Posterior = %6.3f%%\n', k, Q(k)*100, post_views(k)*100);
    end

    fprintf('\n--- Mandate Check ---\n');
    fprintf('Sum of weights: %.2f%% (Req: 100%%)\n', sum(w_opt) * 100);
    fprintf('Max single:     %.2f%% (Req: <= 25%%)\n', max(w_opt) * 100);
    fprintf('Total Equity:   %.2f%% (Req: 30%% - 60%%)\n', sum(w_opt(is_equity)) * 100);
    fprintf('Total Credit:   %.2f%% (Req: <= 30%%)\n', sum(w_opt(is_credit)) * 100);
end

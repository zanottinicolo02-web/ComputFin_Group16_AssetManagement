excel_file = "Exam_Asset_Prices.xlsx";

% Read table with dates as row names (first column)
T = readtable(excel_file, "ReadRowNames", true);
dates = datetime(T.Properties.RowNames);

starttime = datetime("2010-01-04 00:00:00");
endtime   = datetime("2019-12-30 00:00:00");

idx_range = (dates >= starttime) & (dates <= endtime);
prices_train = T{idx_range, :};

% Daily returns for the estimation period
returns_train = diff(prices_train) ./ prices_train(1:end-1, :);

asset_cols = string(T.Properties.VariableNames);
[T_obs, n] = size(returns_train);

% Mandate constraints (same as in 1b)
rf = 0.0;
lb = zeros(n, 1);
ub = 0.25 * ones(n, 1);

equity_idx   = startsWith(asset_cols, "Equity_");
gov_idx      = startsWith(asset_cols, "GovBond_");
real_idx     = startsWith(asset_cols, "RealAsset_");
credit_b_idx = (asset_cols == "Credit_B");

Aeq = ones(1, n);
beq = 1.0;

A = [
    -double(equity_idx);    % Equity >= 30%
     double(equity_idx);    % Equity <= 55%
    -double(gov_idx);       % GovBonds >= 20%
     double(credit_b_idx);  % Credit_B <= 15%
    -double(real_idx);      % RealAssets >= 10%
     double(real_idx)       % RealAssets <= 30%
];
b = [-0.30; 0.55; -0.20; 0.15; -0.10; 0.30];

w0 = ones(n, 1) / n;

opts = optimoptions("fmincon", ...
    "Algorithm", "sqp", ...
    "Display", "off", ...
    "TolFun", 1e-10, ...
    "TolX", 1e-10);

% Bootstrap resampling (E1_MAXSHARPE_RESAMPLED)
rng(2026, "twister");
iterations = 100;
total_weights = zeros(n, 1);
boot_weights = zeros(n, iterations);

for i = 1:iterations
    random_rows_indices = randi(T_obs, T_obs, 1); % Full-day bootstrap with replacement
    boot_returns = returns_train(random_rows_indices, :);

    mu_b  = mean(boot_returns, 1, "omitnan")' * 252;
    cov_b = cov(boot_returns, "omitrows") * 252;

    neg_sharpe_b = @(w) local_neg_sharpe(w, mu_b, cov_b, rf);
    [w_b, ~] = fmincon(neg_sharpe_b, w0, A, b, Aeq, beq, lb, ub, [], opts);

    boot_weights(:, i) = w_b;
    total_weights = total_weights + w_b;
end

final_bootstrapped_weights = total_weights / iterations;

result_table = table(asset_cols', final_bootstrapped_weights, ...
    'VariableNames', ["Asset", "E1_MAXSHARPE_RESAMPLED"]);
disp(result_table);

function val = local_neg_sharpe(w, mu, cov_mat, rf)
    vol = sqrt(max(w' * cov_mat * w, 0));
    if vol < 1e-12
        val = 1e9;
    else
        val = -((w' * mu - rf) / vol);
    end
end
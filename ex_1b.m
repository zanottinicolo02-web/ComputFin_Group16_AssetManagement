excel_file = "Exam_Asset_Prices.xlsx";

% Read table with dates as row names (first column)
T = readtable(excel_file, "ReadRowNames", true);
dates = datetime(T.Properties.RowNames);

starttime = datetime("2010-01-04 00:00:00");
endtime   = datetime("2019-12-30 00:00:00");

idx_range = (dates >= starttime) & (dates <= endtime);
prices_train = T{idx_range, :}; % N_days x n matrix

% Daily returns and annualized parameters (mu and cov)
returns_train = diff(prices_train) ./ prices_train(1:end-1, :);
mu      = mean(returns_train, 1)' * 252;          % n x 1
cov_mat = covariance_annualized(returns_train);  % See below: cov(returns_train, "omitrows") * 252

rf = 0.0; % Risk-free rate
n  = size(prices_train, 2);
asset_cols = string(T.Properties.VariableNames);

% Assume asset_cols (cell array or string array), mu, cov_mat, rf, and w0 already exist

% 1. Max 25% per individual asset (and long-only >= 0%)
lb = zeros(n, 1);
ub = 0.25 * ones(n, 1);

% Helper indices (logical vectors) for groups and individual assets
equity_idx   = startsWith(asset_cols, "Equity_");
gov_idx      = startsWith(asset_cols, "GovBond_");
real_idx     = startsWith(asset_cols, "RealAsset_");
credit_b_idx = (asset_cols == "Credit_B");

% 2. Linear equality constraint: Fully invested (sum(w) == 1.0)
Aeq = ones(1, n);
beq = 1.0;
w0  = ones(n, 1) / n;

% 3. Linear inequality constraints in the form A * w <= b
A = [
    -double(equity_idx);    % -sum(w_eq) <= -0.30  =>  Equity >= 30%
     double(equity_idx);    %  sum(w_eq) <=  0.55  =>  Equity <= 55%
    -double(gov_idx);       % -sum(w_gov) <= -0.20 =>  GovBonds >= 20%
     double(credit_b_idx);  %  w_credit_b <=  0.15 =>  Credit_B <= 15%
    -double(real_idx);      % -sum(w_real) <= -0.10 => RealAssets >= 10%
     double(real_idx)       %  sum(w_real) <=  0.30 => RealAssets <= 30%
];

b = [-0.30; 0.55; -0.20; 0.15; -0.10; 0.30];

opts = optimoptions("fmincon", ...
    "Algorithm", "sqp", ...
    "Display", "off", ...
    "TolFun", 1e-10, ...
    "TolX", 1e-10);

% Helper functions
port_return = @(w) w' * mu;
port_vol    = @(w) sqrt(max(w' * cov_mat * w, 0));
neg_return  = @(w) -(w' * mu);
neg_sharpe  = @(w) -((w' * mu - rf) / max(sqrt(max(w' * cov_mat * w, 0)), 1e-12));

% 1. Global Minimum Variance (GMV)
[w_gmv, ~] = fmincon(port_vol, w0, A, b, Aeq, beq, lb, ub, [], opts);
ret_gmv    = port_return(w_gmv);
vol_gmv    = port_vol(w_gmv);
sharpe_gmv = (ret_gmv - rf) / vol_gmv;

% 2. E1_MAXSHARPE_BASE: Maximum Sharpe
[w_sharpe, ~] = fmincon(neg_sharpe, w0, A, b, Aeq, beq, lb, ub, [], opts);
ret_sharpe    = port_return(w_sharpe);
vol_sharpe    = port_vol(w_sharpe);
sharpe_max    = (ret_sharpe - rf) / vol_sharpe;
E1_MAXSHARPE_MANDATE = w_sharpe;

% 3. Maximum Return (minimizes negative return)
[w_max, ~] = fmincon(neg_return, w0, A, b, Aeq, beq, lb, ub, [], opts);
ret_max    = port_return(w_max);
vol_max    = port_vol(w_max);

fprintf("Global minimum variance: %s\n\n", mat2str(w_gmv', 4));
fprintf("Maximum Sharpe: %s\n\n", mat2str(w_sharpe', 4));
fprintf("Maximum return: %s\n\n", mat2str(w_max', 4));

function c = covariance_annualized(R)
    c = cov(R, "omitrows") * 252;
end

function val = local_neg_sharpe(w, mu, cov, rf)
    vol = sqrt(max(w' * cov * w, 0));
    if vol < 1e-12
        val = 1e9;
    else
        val = -((w' * mu - rf) / vol);
    end
end
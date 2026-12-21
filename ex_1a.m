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
mu   = mean(returns_train, 1)' * 252;          % n x 1
cov_ = cov(returns_train, "omitrows") * 252;

rf = 0.0; % Risk-free rate
n  = size(prices_train, 2);

lb  = zeros(n, 1);          % Long-only
ub  = 0.30 * ones(n, 1);    % Max 30% per asset
Aeq = ones(1, n);           % Fully invested: sum(w) = 1
beq = 1.0;
w0  = ones(n, 1) / n;

opts = optimoptions("fmincon", ...
    "Algorithm", "sqp", ...
    "Display", "off", ...
    "TolFun", 1e-10, ...
    "TolX", 1e-10);

port_return = @(w) w' * mu;
port_vol    = @(w) sqrt(max(w' * cov_ * w, 0));

% E1_GMV_BASE: Global Minimum Variance
[w_gmv, ~] = fmincon(@(w) port_vol(w), w0, [], [], Aeq, beq, lb, ub, [], opts);
ret_gmv    = port_return(w_gmv);
vol_gmv    = port_vol(w_gmv);
sharpe_gmv = (ret_gmv - rf) / max(vol_gmv, 1e-12);

% E1_MAXSHARPE_BASE: Maximum Sharpe
neg_sharpe = @(w) local_neg_sharpe(w, mu, cov_, rf);
[w_sharpe, ~] = fmincon(neg_sharpe, w0, [], [], Aeq, beq, lb, ub, [], opts);
ret_sharpe    = port_return(w_sharpe);
vol_sharpe    = port_vol(w_sharpe);
sharpe_max    = (ret_sharpe - rf) / max(vol_sharpe, 1e-12);

% Efficient Frontier
[w_max_ret, ~] = fmincon(@(w) -port_return(w), w0, [], [], Aeq, beq, lb, ub, [], opts);
ret_max        = port_return(w_max_ret);


target_returns = linspace(ret_gmv, ret_max, 50);

frontier_vol = zeros(size(target_returns));
frontier_ret = zeros(size(target_returns));

for k = 1:length(target_returns)
    r_target = target_returns(k);

    Aeq_k = [Aeq; mu'];
    beq_k = [beq; r_target];

    [w_k, ~] = fmincon(port_vol, w0, [], [], Aeq_k, beq_k, lb, ub, [], opts);
    frontier_vol(k) = port_vol(w_k);
    frontier_ret(k) = port_return(w_k);
end

plot(frontier_vol, frontier_ret, 'LineWidth', 2);
xlabel('Volatility (Standard Deviation)');
ylabel('Expected Return');
title('Efficient Frontier');
grid on;

function c = covariance_annualized(R)
    c = cov(R, "omitrows") * 252;
end

function val = local_neg_sharpe(w, mu, cov_, rf)
    vol = sqrt(max(w' * cov_ * w, 0));
    if vol < 1e-12
        val = 1e9;
    else
        val = -((w' * mu - rf) / vol);
    end
end
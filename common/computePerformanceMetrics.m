function metrics = computePerformanceMetrics(ret, periodsPerYear, rfAnnual)
%COMPUTEPERFORMANCEMETRICS Basic backtest performance statistics.
% MATLAB R2020b compatible.
%
% INPUTS
% ret            : T x 1 vector of simple periodic returns
% periodsPerYear : 252 for daily data, 12 for monthly data
% rfAnnual       : annual risk-free rate in decimal form (e.g. 0.01)
%
% OUTPUT
% metrics        : one-row table with AnnReturn, AnnVol, MaxDrawdown,
%                  Sharpe and Calmar

    ret = ret(:);
    ret = ret(~isnan(ret));

    if isempty(ret)
        error('Return series is empty after removing NaNs.');
    end

    if any(ret <= -1)
        error('Simple returns must be greater than -100%%.');
    end

    nObs = length(ret);

    % Wealth index, starting from 1
    wealth = cumprod(1 + ret);

    % Geometric annualized return
    annReturn = wealth(end)^(periodsPerYear / nObs) - 1;

    % Annualized volatility
    annVol = std(ret, 0) * sqrt(periodsPerYear);

    % Convert annual risk-free rate into periodic rate
    %rfPeriod = (1 + rfAnnual)^(1 / periodsPerYear) - 1;

    % Annualized Sharpe ratio
    if annVol > 0
        sharpe = (annReturn - rfAnnual) / annVol;
    else
        sharpe = NaN;
    end
    % Maximum drawdown
    wealthWithStart = [1; wealth];
    runningMax = cummax(wealthWithStart);
    drawdown = wealthWithStart ./ runningMax - 1;
    maxDrawdown = min(drawdown);

    % Calmar ratio
    if maxDrawdown < 0
        calmar = annReturn / abs(maxDrawdown);
    else
        calmar = NaN;
    end

    metrics = table(annReturn, annVol, maxDrawdown, sharpe, calmar, ...
        'VariableNames', {'AnnReturn','AnnVol','MaxDrawdown','Sharpe','Calmar'});
end

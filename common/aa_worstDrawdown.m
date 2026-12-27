function [mdd, peak, trough] = aa_worstDrawdown(r, dates)
% maximum drawdown of the daily returns r and its dates
% (dates starts from the day before the first return)

    wealth = cumprod([1; 1+r]);
    dd = wealth./cummax(wealth) - 1;
    [mdd,i] = min(dd);
    [~,j] = max(wealth(1:i));
    peak = dates(j);
    trough = dates(i);
end

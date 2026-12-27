function Perf = aa_perfTable(Rp, labels, cfg)
% the five performance metrics, one row per column of Rp

    Perf = table();
    for p = 1:size(Rp,2)
        Perf = [Perf; computePerformanceMetrics(Rp(:,p), cfg.periodsPerYear, cfg.rf)];
    end
    Perf.Properties.VariableNames = {'CAGR','AnnVol','MaxDrawdown','Sharpe','Calmar'};
    Perf.Properties.RowNames = labels;
end

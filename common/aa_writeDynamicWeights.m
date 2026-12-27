function aa_writeDynamicWeights(cfg, D, BT)
% all the decisions of the backtest in the DYNAMIC_WEIGHTS sheet

    W = BT.weights;
    W(abs(W) < 1e-10) = 0;
    W = W./sum(W,1);

    K = size(W,2);
    n = K*D.N;
    k = repelem((1:K)',D.N);
    Tab = table(repmat({cfg.groupID},n,1), repmat({cfg.version},n,1), ...
        repmat({'E4_STRATEGY'},n,1), BT.formationDates(k), BT.effectiveDates(k), ...
        repmat(D.names',K,1), W(:), ...
        'VariableNames',{'Group_ID','Version','Strategy_ID','Formation_Date', ...
        'Effective_From','Asset','Weight'});
    writetable(Tab, cfg.weightsFile, 'Sheet','DYNAMIC_WEIGHTS');
end

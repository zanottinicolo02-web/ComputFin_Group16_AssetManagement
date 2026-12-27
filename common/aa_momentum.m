function mom = aa_momentum(Rhist, dHist, date0, lookback, skip)
% return over 'lookback' months leaving out the last 'skip' ones,
% empty if the history is too short

    levels = [ones(1,size(Rhist,2)); cumprod(1+Rhist,1)];
    TT = array2timetable(levels,'RowTimes',[date0; dHist]);
    TT = retime(TT,'monthly','lastvalue');
    P = TT.Variables;
    m = size(P,1) - skip;
    if m > lookback
        mom = (P(m,:)./P(m-lookback,:) - 1)';
    else
        mom = [];
    end
end

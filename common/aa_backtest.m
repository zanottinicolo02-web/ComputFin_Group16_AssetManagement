function BT = aa_backtest(D, weightFcn, costBps, maxWeight)
% monthly backtest: weights decided at month end with the data up to that
% day, held from the next trading day until the next decision

    R = D.R;
    dates = D.retDates;
    [T,N] = size(R);

    TT = array2timetable((1:T)','RowTimes',dates,'VariableNames',{'row'});
    TT = retime(TT,'monthly','lastvalue');
    monthEnd = TT.row(TT.row < T);
    dec = [0; monthEnd];                    % 0 = first price date, no returns yet
    K = numel(dec);

    W = zeros(N,K);
    held = zeros(T,N);
    for k = 1:K
        w = weightFcn(R(1:dec(k),:), dates(1:dec(k)));
        if abs(sum(w)-1) > 1e-6 || any(w < -1e-8) || any(w > maxWeight+1e-8)
            error('Decision %d: weights not allowed.', k);
        end
        W(:,k) = w;
        held(dec(k)+1:T,:) = repmat(w',T-dec(k),1);   % until the next decision
    end
    gross = sum(held.*R,2);

    turnover = [0; sum(abs(diff(W,1,2)),1)'];   % initial entry ignored
    dailyTurnover = zeros(T,1);
    dailyTurnover(dec+1) = turnover;

    BT.gross = gross;
    BT.dailyTurnover = dailyTurnover;
    BT.net = gross - costBps/1e4*dailyTurnover;
    BT.weights = W;
    BT.held = held;
    BT.formationDates = [D.dates(1); dates(monthEnd)];
    BT.effectiveDates = dates(dec+1);
    BT.annualTurnover = sum(turnover)/(days(dates(end)-D.dates(1))/365.25);
end

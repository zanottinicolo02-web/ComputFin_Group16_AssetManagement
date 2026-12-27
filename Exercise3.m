% Exercise 3 - Tail risk versus risk diversification
% Group 16, version C

clear; close all; clc;
addpath(fullfile(fileparts(mfilename('fullpath')),'common'));

cfg = aa_config();
D = aa_loadData(cfg);
ppy = cfg.periodsPerYear;
N = D.N;

mu = mean(D.Rest,1)'*ppy;
Sigma = cov(D.Rest)*ppy;

%% 3a - three portfolios, same mandate
M = aa_mandate(D, 0.25, { {'Equity'},                         0.30, Inf  ;
                          {'Credit'},                         -Inf, 0.30 ;
                          {'Government Bonds','Real Assets'}, 0.25, Inf  });

% MDP = max Sharpe with the volatilities as expected returns
wMDP = estimateMaxSharpeRatio(aa_portfolio(D, sqrt(diag(Sigma)), Sigma, M));
[wERC,ercObj] = aa_riskBudget(Sigma, M, ones(N,1)/N);
[wMinES,esMin] = aa_minES(D.Rest, 0.95, M);

W = [wMDP wERC wMinES];
ids = {'E3_MDP','E3_ERC','E3_MINES'};
labels = {'MDP','ERC','MinES'};
slack = zeros(3,3);
for p = 1:3
    [slack(:,p),cap] = checkMandate(W(:,p), M);
    fprintf('%s, at the cap: %s\n', labels{p}, strjoin(D.names(cap),', '));
end

RRC = W.*(Sigma*W)./sum(W.*(Sigma*W),1);      % volatility risk contributions
Diag = diagnostics(W, labels, D, mu, Sigma);
Diag.RRCerror = sum((RRC-1/N).^2,1)';
fprintf('\nWeights (%%)\n');
disp(array2table(round(100*W,2), 'RowNames',D.names, 'VariableNames',labels));
fprintf('Distance from the group limits (%%, 0 = binding)\n');
disp(array2table(round(100*slack,2), 'RowNames',M.rowNames, 'VariableNames',labels));
fprintf('Relative risk contributions (%%)\n');
disp(array2table(round(100*RRC,2), 'RowNames',D.names, 'VariableNames',labels));
disp(Diag);
fprintf('Daily ES 95%% of MinES: %.4f%%, ERC objective: %.4f\n', 100*esMin, ercObj);
[wFree,obj] = aa_riskBudget(Sigma, aa_mandate(D,1), ones(N,1)/N);
fprintf('ERC without the mandate (objective %.1e), group weights: %s\n\n', obj, ...
    sprintf('%.1f%%  ', 100*D.Gmat*wFree));

fig = figure('Position',[100 100 800 330]);
bar(100*W); ylim([0 30]);
set(gca,'XTick',1:N,'XTickLabel',D.names,'TickLabelInterpreter','none');
xtickangle(30); ylabel('Weight (%)'); grid on;
legend(labels, 'Location','northoutside', 'Orientation','horizontal');
saveFigure(fig, cfg, 'E3a_weights');

%% 3b - tail risk 2010-2019
alphas = [0.95 0.99];
measures = {'HistVaR95','HistVaR99','HistES95','HistES99', ...
            'GaussVaR95','GaussVaR99','GaussES95','GaussES99','AnnVol'};
tail = zeros(3,9);
for p = 1:3
    T = tailRisk(D.Rest, W(:,p), alphas);
    tail(p,:) = [T.HistVaR T.HistES T.GaussVaR T.GaussES T.AnnVol];
end
[~,order] = sort(tail,1);
[~,ranks] = sort(order,1);                    % 1 = lowest risk
Tail = array2table(100*tail, 'RowNames',labels, 'VariableNames',measures);
Rank = array2table(ranks, 'RowNames',labels, 'VariableNames',measures);
fprintf('One-day VaR and ES, annual volatility (%%)\n'); disp(Tail);
fprintf('Ranking (1 = lowest risk)\n'); disp(Rank);

fig = figure('Position',[100 100 800 330]);
bar(100*tail(:,1:8)');
set(gca,'XTick',1:8,'XTickLabel',measures(1:8)); xtickangle(30);
ylabel('One-day loss (%)'); grid on;
legend(labels, 'Location','northoutside', 'Orientation','horizontal');
saveFigure(fig, cfg, 'E3b_tailrisk');

%% 3c - Component VaR of ERC and MinES
fig = figure('Position',[100 100 900 400]);
for p = 2:3
    C = componentVaR(D.Rest, W(:,p), 0.95);
    CompVaR.(labels{p}) = table(100*W(:,p), 100*C.MVaR, 100*C.CVaR, 100*C.CVaRshare, ...
        100*C.RRC, 100*C.ESshare, 'RowNames',D.names, 'VariableNames', ...
        {'Weight','MarginalVaR','ComponentVaR','ShareOfVaR','VolRRC','ShareOfHistES'});
    fprintf('%s: Gaussian VaR 95%% = %.3f%%\n', labels{p}, 100*C.VaR);
    disp(CompVaR.(labels{p}));
    disp(array2table(100*D.Gmat*[C.CVaRshare C.RRC C.ESshare], 'RowNames',D.groupNames, ...
        'VariableNames',{'ShareOfVaR','VolRRC','ShareOfHistES'}));

    subplot(1,2,p-1);
    bar(100*[C.RRC C.CVaRshare C.ESshare]); hold on; yline(100/N,'k--');
    set(gca,'XTick',1:N,'XTickLabel',D.names,'TickLabelInterpreter','none');
    xtickangle(45); ylabel('Share of risk (%)'); grid on; title(labels{p});
    legend({'Volatility','Gaussian VaR','Historical ES','1/N'}, 'Location','southoutside', ...
        'NumColumns',2);
end
saveFigure(fig, cfg, 'E3c_attribution');

%% 3c - Evaluation Period 2020-2023
rEval = D.Reval*W;
Perf = aa_perfTable(rEval, labels, cfg);
realized = zeros(3,4);
for p = 1:3
    T = tailRisk(D.Reval, W(:,p), alphas);
    realized(p,:) = [T.HistVaR T.HistES];
end
Realized = array2table(100*realized, 'RowNames',labels, 'VariableNames',measures(1:4));
Realized.DaysBeyondVaR95 = 100*mean(-rEval > tail(:,1)',1)';    % in-sample VaR, 5% expected
fprintf('Performance 2020-2023\n'); disp(Perf);
fprintf('Realized VaR and ES 2020-2023 (%%)\n'); disp(Realized);

wealth = cumprod([ones(1,3); 1+rEval],1);
plotDates = [D.estDates(end); D.evalDates];
for p = 1:3
    [mdd,peak,trough] = aa_worstDrawdown(rEval(:,p), plotDates);
    [worst,i] = min(rEval(:,p));
    fprintf('%s: drawdown %.2f%% from %s to %s, worst day %.2f%% on %s\n', labels{p}, 100*mdd, ...
        datestr(peak,'dd/mm/yyyy'), datestr(trough,'dd/mm/yyyy'), ...
        100*worst, datestr(D.evalDates(i),'dd/mm/yyyy'));
    in = D.evalDates > peak & D.evalDates <= trough;
    fprintf('    %d days, contributions of the groups: %s\n', sum(in), ...
        sprintf('%.1f%%  ', 100*D.Gmat*(W(:,p).*sum(D.Reval(in,:),1)')));
end

fig = figure('Position',[100 100 800 460]);
subplot(2,1,1);
plot(plotDates, 100*wealth, 'LineWidth',1.4); grid on; ylabel('Wealth');
xlim(plotDates([1 end]));
legend(labels, 'Location','northoutside', 'Orientation','horizontal');
subplot(2,1,2);
plot(plotDates, 100*(wealth./cummax(wealth,1)-1), 'LineWidth',1.2); grid on;
ylabel('Drawdown (%)'); xlim(plotDates([1 end]));
saveFigure(fig, cfg, 'E3c_evaluation');

%% Output
for p = 1:3
    writeStaticWeights(cfg, D, ids{p}, W(:,p));
end
save(fullfile(cfg.workDir,'Exercise3_results.mat'), 'W','ids','labels','RRC','Diag', ...
    'Tail','Rank','CompVaR','Perf','Realized');

%% Functions
function [slack, atCap] = checkMandate(w, M)
% error if w breaks the mandate, otherwise distance from the group limits
% (0 = binding) and assets at the maximum weight

    tol = 1e-6;
    slack = M.b - M.A*w;
    if abs(sum(w)-1) > tol || any(w < -tol) || any(w > M.ub+tol) || any(slack < -tol)
        error('Portfolio outside the mandate.');
    end
    atCap = find(w > M.ub-tol);
end

function S = diagnostics(W, labels, D, mu, Sigma)
% construction diagnostics, one row per portfolio (columns of W)

    vol = sqrt(diag(Sigma));
    ExpReturn = W'*mu;
    AnnVol = sqrt(sum(W.*(Sigma*W),1))';
    MaxWeight = max(W,[],1)';
    HHI = sum(W.^2,1)';
    EffN = 1./HHI;
    DivRatio = (W'*vol)./AnnVol;
    S = table(ExpReturn,AnnVol,MaxWeight,HHI,EffN,DivRatio,'RowNames',labels);

    Expo = (D.Gmat*W)';
    for g = 1:numel(D.groupNames)
        S.(matlab.lang.makeValidName(D.groupNames{g})) = Expo(:,g);
    end
end

function T = tailRisk(R, w, alphas)
% one-day historical and Gaussian VaR/ES of portfolio w, as positive losses

    loss = sort(-R*w,'descend');
    muP = mean(R,1)*w;
    sigmaP = sqrt(w'*cov(R)*w);
    for a = 1:numel(alphas)
        T.HistVaR(a) = quantile(loss,alphas(a));
        k = (1-alphas(a))*numel(loss);      % days in the tail, can be fractional
        m = floor(k);
        T.HistES(a) = (sum(loss(1:m)) + (k-m)*loss(m+1))/k;
        z = norminv(alphas(a));
        T.GaussVaR(a) = -muP + z*sigmaP;
        T.GaussES(a)  = -muP + sigmaP*normpdf(z)/(1-alphas(a));
    end
    T.AnnVol = sigmaP*sqrt(252);
end

function C = componentVaR(R, w, alpha)
% Gaussian marginal and component VaR, with the shares of volatility and of
% historical ES coming from each asset

    mu = mean(R,1)';
    Sigma = cov(R);
    sigmaP = sqrt(w'*Sigma*w);
    z = norminv(alpha);

    C.VaR  = -w'*mu + z*sigmaP;
    C.MVaR = -mu + z*(Sigma*w)/sigmaP;
    C.CVaR = w.*C.MVaR;                     % sums to VaR
    C.CVaRshare = C.CVaR/C.VaR;
    C.RRC = w.*(Sigma*w)/sigmaP^2;

    [~,order] = sort(R*w);                  % worst days first
    k = (1-alpha)*size(R,1);
    m = floor(k);
    L = R(order(1:m+1),:).*w';
    tail = sum(L(1:m,:),1) + (k-m)*L(m+1,:);
    C.ESshare = (tail/sum(tail))';
end

function writeStaticWeights(cfg, D, portfolioID, w)
% fill the rows of one portfolio in the STATIC_WEIGHTS sheet

    w(abs(w) < 1e-10) = 0;

    C = readcell(cfg.weightsFile,'Sheet','STATIC_WEIGHTS');
    rows = find(strcmp(C(:,4),portfolioID));
    [~,loc] = ismember(C(rows,5),D.names);
    writecell(repmat({cfg.groupID},D.N,1), cfg.weightsFile, ...
        'Sheet','STATIC_WEIGHTS','Range',sprintf('A%d',rows(1)));
    writematrix(w(loc), cfg.weightsFile, ...
        'Sheet','STATIC_WEIGHTS','Range',sprintf('F%d',rows(1)));
end

function saveFigure(fig, cfg, name)
    if isprop(fig,'Theme'), fig.Theme = 'light'; end   % MATLAB can be in dark mode
    set(fig,'Color','w');
    exportgraphics(fig,fullfile(cfg.figDir,[name '.png']),'Resolution',300);
end

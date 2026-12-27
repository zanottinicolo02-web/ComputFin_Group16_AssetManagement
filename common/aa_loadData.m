function D = aa_loadData(cfg)
% prices, asset groups and daily simple returns split by period

    TBL = readtable(cfg.pricesFile,'PreserveVariableNames',true);
    dates  = TBL{:,1};
    names  = TBL.Properties.VariableNames(2:end);
    prices = TBL{:,2:end};
    if ~isdatetime(dates), dates = datetime(dates); end

    valid  = ~any(ismissing(prices),2);
    dates  = dates(valid);
    prices = prices(valid,:);

    MAP = readtable(cfg.mappingFile);
    [found,loc] = ismember(names,MAP.Asset);
    if ~all(found), error('Asset missing in the mapping file.'); end
    groups = MAP.Group(loc)';
    groupNames = unique(groups,'stable');
    Gmat = zeros(numel(groupNames),numel(names));   % groups x assets, 0/1
    for g = 1:numel(groupNames)
        Gmat(g,:) = strcmp(groups,groupNames{g});
    end

    % returns on the full series, then split
    R = prices(2:end,:)./prices(1:end-1,:) - 1;
    retDates = dates(2:end);
    isEst  = retDates >= cfg.estStart  & retDates <= cfg.estEnd;
    isEval = retDates >= cfg.evalStart & retDates <= cfg.evalEnd;

    D.names = names;
    D.groups = groups;
    D.groupNames = groupNames;
    D.Gmat = Gmat;
    D.N = numel(names);
    D.dates = dates;
    D.prices = prices;
    D.R = R;
    D.retDates = retDates;
    D.Rest  = R(isEst,:);
    D.Reval = R(isEval,:);
    D.estDates  = retDates(isEst);
    D.evalDates = retDates(isEval);
end

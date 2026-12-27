function cfg = aa_config()
% paths, periods and settings shared by all the scripts

    cfg.root = fileparts(fileparts(mfilename('fullpath')));

    % exam files in 'Input files', in ../Exam or in this folder
    cfg.dataDir = fullfile(cfg.root,'Input files');
    if ~exist(cfg.dataDir,'dir'), cfg.dataDir = fullfile(cfg.root,'..','Exam'); end
    if ~exist(cfg.dataDir,'dir'), cfg.dataDir = cfg.root; end
    cfg.pricesFile   = fullfile(cfg.dataDir,'Exam_Asset_Prices.xlsx');
    cfg.mappingFile  = fullfile(cfg.dataDir,'Exam_Asset_Mapping.xlsx');
    cfg.blRefFile    = fullfile(cfg.dataDir,'BL_Reference_Weights_C.xlsx');
    cfg.templateFile = fullfile(cfg.dataDir,'Weights_Template_Version_C.xlsx');

    cfg.weightsFile = fullfile(cfg.root,'Group16_Weights.xlsx');
    cfg.workDir = fullfile(cfg.root,'..','Group16_AA_work');   % figures and .mat
    cfg.figDir  = fullfile(cfg.workDir,'figures');
    if ~exist(cfg.workDir,'dir'), mkdir(cfg.workDir); end
    if ~exist(cfg.figDir,'dir'),  mkdir(cfg.figDir);  end

    cfg.groupID = 'Group16';
    cfg.version = 'C';
    cfg.periodsPerYear = 252;
    cfg.rf = 0;
    cfg.seed = 2026;

    cfg.estStart  = datetime(2010,1,4);
    cfg.estEnd    = datetime(2019,12,30);
    cfg.evalStart = datetime(2020,1,6);
    cfg.evalEnd   = datetime(2023,12,29);

    % the first time copy the template and fill the INFO sheet
    if ~exist(cfg.weightsFile,'file')
        copyfile(cfg.templateFile,cfg.weightsFile);
        writecell({cfg.groupID,cfg.version,'Dynamic','Monthly'}, ...
            cfg.weightsFile,'Sheet','INFO','Range','A2');
    end
end

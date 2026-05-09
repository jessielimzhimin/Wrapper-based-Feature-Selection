% -------------------------------------------------------------------%
% Wrapper-based feature selection method demo version                 %
%-------------------------------------------------------------------%

%---Input------------------------------------------------------------
% feat     3 feature vector (instances x features)
% label    : label vector (instances x 1)
% N        : Number of solutions
% max_Iter : Maximum number of iterations
% CR       : Crossover rate

%---Output-----------------------------------------------------------
% sFeat    : Selected features (instances x features)
% Sf       : Selected feature index
% Nf       : Number of selected features
% curve    : Convergence curve
%--------------------------------------------------------------------


%% Wrapper-based feature selection
clc
clear
close all

for i = 1:1
    % Select benchmark data set
    addpath('Dataset\')
    % DS1: Breast Cancer Wisconsin (Original) Data Set     % DS16: Diabetes Data Set
    % DS2: Breast Cancer Wisconsin (Diagnostic) Data Set   % DS17: MONK 1 Problem Data Set
    % DS3: Dermatology Data Set                            % DS18: Connectionist Bench (Sonar, Mines vs. Rocks) Data Set
    % DS4: Glass Identification Data Set                   % DS19: Parkinsons Data Set
    % DS5: Lymphography Data Set                           % DS20: Waveform Database Generator (Version 1) Data Set
    % DS6: Lung Cancer Data Set                            % DS21: Yeast Data Set
    % DS7: Multiple Features Data Set                      % DS22: Blood Transfusion Service Center Data Set
    % DS8: Statlog (Heart) Data Set                        % DS23: Wine Data Set
    % DS9: Ionosphere Data Set                             % DS24: Maternal Health Risk Data Set
    % DS10: Iris Data Set                                  % DS25: Zoo Data Set
    % DS11: Arrhythmia Data Set                            % DS26: ILPD (Indian Liver Patient Dataset) Data Set
    % DS12: Ovarian Data Set                               % DS27: Semeion Handwritten Digit Data Set
    % DS13: Echocardiogram Data Set                        % DS28: Letter Recognition Data Set
    % DS14: Haberman's Survival Data Set                   % DS29: Balance Scale Data Set
    % DS15: Liver Disorders Data Set                       % DS30: Climate Model Simulation Crashes Data Set

    % DS31: Darwin Data Set (452 features)
    % DS32: Person Classification Gait Data Set (321 features)
    % DS33: Gastrointestinal Lesions in Regular Colonoscopy Data Set (698 features)
    % DS34: Parkinson's Disease Classification Data Set (754 features)
    % DS35: TUNADROMD Data Set (242 features)
    % DS36: Ultrasonic flowmeter diagnostics (Meter C and D) (37 features)

    DataSet_Index = i;
    [feat, label] = Load_UCI_Data(DataSet_Index);

    % Select algorithm
    % 1: PSO
    % 2: MGO        
    % 3: SFOA
    % 4: DRA
    % 5: HSMAOA
    % 6: SRA

    Select_Algorithm = 1; 
    List_Algorithm = {'PSO','MGO','SFOA','DRA','HSMAOA','SRA'};
    Algorithm_Name = char(List_Algorithm(Select_Algorithm));
    disp(['Select Algorithm = ', Algorithm_Name])
    addpath (['Algorithm\' Algorithm_Name])
    % Set 20% data as validation set
    ho = 0.2;
    % Hold-out method
    HO = cvpartition(label,'HoldOut',ho,'Stratify',false);

    % Parameter setting
    N = 20;         % Population size (20)
    max_FEs = 2000; % Maximum fitness evaluation number (2000)
    CR = 0.9;       % Crossover rate (0.9)
    max_Run = 5;   % Maximum simulation run (30 Runs)

    for r = 1: max_Run

        tic

        switch Algorithm_Name
            
            case 'PSO' % Particle Swarm Optimization (PSO)
                [sFeat,Sf,Nf,curve, ErrorCurve] = jPSO(feat,label,N,max_FEs,HO);

            case 'MGO' % Moss Growth Optimization (2024)
                [sFeat,Sf,Nf,curve, ErrorCurve] = jMGO(feat,label,N,max_FEs,HO);

            case 'SFOA' % Starfish optimization algorithm, 2024
                [sFeat,Sf,Nf,curve, ErrorCurve] = jSFOA(feat,label,N,max_FEs,HO);

            case 'DRA' % Divine Religious Algorithm (2025)
                [sFeat,Sf,Nf,curve, ErrorCurve] = jDRA(feat,label,N,max_FEs,HO);

            case 'HSMAOA' %Self-Adaptive Hierarchical Arithmetic Optimization Algorithm (2025)
                [sFeat,Sf,Nf,curve, ErrorCurve] = HSMAOA(feat,label,N,max_FEs,HO);

            case 'SRA' % Schrödinger Optimizer (SRA) (2025)
                [sFeat,Sf,Nf,curve, ErrorCurve] = jSRA(feat,label,N,max_FEs,HO);
        end

        disp(['Run = ' num2str(r) ', best (' Algorithm_Name ') = ' num2str(curve(end))])
        Time_Per_Run(r)=toc; %Original
        Nf_All(r,1) = Nf;
        curve_All(r,:) = curve(end-max_FEs+1:end);
        ErrorCurve_All(r,:) = ErrorCurve(end-max_FEs+1:end);
        Sf_All{r} = Sf;
        %newly add to capture the feature subset size for each FEs in each run
        [~, total_feat]=size(feat);
        alpha = 0.99;
        FeatureSubsetSize_All(r,:)= floor(total_feat*(curve_All(r,:)-alpha*ErrorCurve_All(r,:))/(1-alpha));
        for k = 1:length(curve)
            raw = (curve(k) - alpha*ErrorCurve(k))/(1-alpha);
            if raw < 0
                fprintf('k=%d: F=%.4f,  E=%.4f,  raw=%.4f\n', k, curve(k), ErrorCurve(k), raw);
                break;
            end
        end
    end

    %% Post analysis based on results obtained
    % (1) Mean classification error
    Mean_Error = mean(ErrorCurve_All(:,end));
    % (2) Standard deviation of classification error
    StdDev_Error = std(ErrorCurve_All(:,end));
    % (3) Mean classification accuracy
    Mean_Acc = mean(1-ErrorCurve_All(:,end));
    % (4) Standard deviation of classification accurary
    StdDev_Acc = std(1-ErrorCurve_All(:,end));
    % (5) Average number of selected features
    Ave_Nf = mean(Nf_All);
    % (6) Ratio of feature being selected
    Ratio_NF = Ave_Nf/size(feat,2);
    % (7) Average time to complete
    Ave_Time = mean(Time_Per_Run);
    % (7) Average fitness
    All_Fitness = curve_All(:,end);
    Ave_Fitness = mean(All_Fitness);
    clc
    disp(['Summary of results by ' Algorithm_Name ' for Dataset = ' num2str(DataSet_Index)])
    disp(['Mean error = '  num2str(Mean_Error)])
    disp(['StdDev_Error = '  num2str(StdDev_Error)])
    disp(['Mean_Acc = '  num2str(Mean_Acc)])
    disp(['StdDev_Acc = '  num2str(StdDev_Acc)])
    disp(['Average Selected Features = '  num2str(Ave_Nf)])
    disp(['Total Features = '  num2str(size(feat,2))])
    disp(['Ratio_Nf = '  num2str(Ratio_NF)])
    disp(['Average Time = '  num2str(Ave_Time)])
    disp(['Average Fitness = '  num2str(Ave_Fitness)])

    %% Graph Plotting
    % Plot convergence curve
    figure(1)
    plot(1:max_FEs,mean(curve_All));
    xlabel('Number of Fitness Evaluation');
    ylabel('Fitness Value');
    title(Algorithm_Name); grid on;
    figurename1 = [Algorithm_Name '_Convergence_DS_' num2str(DataSet_Index)];
    saveas(gcf,figurename1,'tiff')
    set(gcf,'Visible','off','Renderer','painters'); drawnow;
    outdir = 'Figure Result';
    if ~exist(outdir, 'dir')
        mkdir(outdir);
    end
    saveas(gcf,(fullfile(outdir,figurename1)),'tiff')

    % Plot error curve
    figure(2)
    plot(1:max_FEs,mean(ErrorCurve_All));
    xlabel('Number of Fitness Evaluation');
    ylabel('Classification Error');
    title(Algorithm_Name); grid on;
    figurename2 = [Algorithm_Name '_Error_DS_' num2str(DataSet_Index)];
    % saveas(gcf,figurename2,'tiff')
    %saveas(gcf,(fullfile('Figure Result',figurename2)),'tiff')

    % Newly Added - Plot feature subset size curve
    figure(3)
    plot(1:max_FEs,mean(FeatureSubsetSize_All));
    xlabel('Number of Fitness Evaluation');
    ylabel('Feature Subset Size');
    title(Algorithm_Name); grid on;
    figurename3 = [Algorithm_Name '_FeatureSubsetSize_DS_' num2str(DataSet_Index)];
    % saveas(gcf,figurename2,'tiff')
    %saveas(gcf,(fullfile('Figure Result',figurename3)),'tiff')

    % Newly Added - Plot Accuracy vs Feature Subset Size curve
    figure (4)
    Plot_Accuracy_vs_FeatureSubsetSize(ErrorCurve_All, FeatureSubsetSize_All);
    % Save the figure
    figurename4 = [Algorithm_Name '_AccuracyvsFeatureSubsetSize_DS_' num2str(DataSet_Index)];
    saveas(gcf, fullfile('Figure Result', figurename4), 'tiff');

    % %% Post analysis based on results obtained
    % % (1) Mean classification error
    % Mean_Error = mean(ErrorCurve_All(:,end));
    % % (2) Standard deviation of classification error
    % StdDev_Error = std(ErrorCurve_All(:,end));
    % % (3) Mean classification accuracy
    % Mean_Acc = mean(1-ErrorCurve_All(:,end));
    % % (4) Standard deviation of classification accurary
    % StdDev_Acc = std(1-ErrorCurve_All(:,end));
    % % (5) Average number of selected features
    % Ave_Nf = mean(Nf_All);
    % % (6) Ratio of feature being selected
    % Ratio_NF = Ave_Nf/size(feat,2);
    % % (7) Average time to complete
    % Ave_Time = mean(Time_Per_Run);
    % % (7) Average fitness
    % All_Fitness = curve_All(:,end);
    % Ave_Fitness = mean(All_Fitness);
    %
    % disp(['Summary of results by ' Algorithm_Name ' for Dataset = ' num2str(DataSet_Index)])
    % disp(['Mean error = '  num2str(Mean_Error)])
    % disp(['StdDev_Error = '  num2str(StdDev_Error)])
    % disp(['Mean_Acc = '  num2str(Mean_Acc)])
    % disp(['StdDev_Acc = '  num2str(StdDev_Acc)])
    % disp(['Average Selected Features = '  num2str(Ave_Nf)])
    % disp(['Total Features = '  num2str(size(feat,2))])
    % disp(['Ratio_Nf = '  num2str(Ratio_NF)])
    % disp(['Average Time = '  num2str(Ave_Time)])
    % disp(['Average Fitness = '  num2str(Ave_Fitness)])

    %% Save the results of multiple run into a single mat file
    filename = [Algorithm_Name '_Result_DS_' num2str(DataSet_Index) '.mat'];
    outdir = 'Data Result';
    if ~exist(outdir, 'dir')
        mkdir(outdir);
    end
    filelocation = fullfile(outdir ,filename);
    save(filelocation,'Nf_All', 'curve_All', 'Sf_All', 'ErrorCurve_All', ...
        'Mean_Error', 'StdDev_Error', 'Mean_Acc', 'StdDev_Acc', 'Ave_Nf',...
        'Ratio_NF', 'Ave_Time', 'All_Fitness', 'Ave_Fitness', 'N', ...
        'max_FEs', "CR", 'max_Run', 'FeatureSubsetSize_All');
    clearvars -except i
end
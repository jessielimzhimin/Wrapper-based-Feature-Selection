function [feat, label] = Load_UCI_Data(DataSet_Index)

if nargin == 0
    clc
    close all
    clear all
    addpath('Dataset\')
    DataSet_Index = 34;
end

% More datasets can be found from the UCI Machine Learning Repository
% https://archive.ics.uci.edu/ml/datasets.php
% Feel free to expand the datasets by increasing the case number in the switch-case
switch DataSet_Index

    case 1
        % Breast Cancer Wisconsin (Original) Data Set
        % https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Original%29
        disp('Loading DS1 - Breast Cancer Wisconsin (Original) Data Set')
        fileID = fopen('breast-cancer-wisconsin.data');
        %fmt = repmat('%f', [569, 11]);
        format = repmat('%f', [1, 11]);
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end,2:end-1); %row, column
        label1 = C{1,1}(:,end);
        index_2 = find(label1 == 2);
        index_4 = find(label1 == 4);
        label(index_2,1) = 0;
        label(index_4,1) = 1;
        x=1;

    case 2
        % Breast Cancer Wisconsin (Diagnostic) Data Set
        % https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29
        disp('Loading DS 2 - Breast Cancer Wisconsin (Diagnostic) Data Set')
        fileID = fopen('wdbc.data');
        format = ['%f%s' repmat('%f', [1, 30])];
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,3};
        label1 = cell2mat(C{1,2});
        index_M = find(label1 == 'M');
        index_B = find(label1 == 'B');
        label(index_M,1) = 0;
        label(index_B,1) = 1;

    case 3
        % Dermatology Data Set
        % https://archive.ics.uci.edu/ml/datasets/Dermatology
        disp('Loading DS 3 - Dermatology Data Set')
        fileID = fopen('dermatology.data');
        format = repmat('%f', [1, 35]);
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(:, 1:end-1);
        label = C{1,1}(:, end);

    case 4
        % Glass Identification Data Set
        % https://archive.ics.uci.edu/ml/datasets/Glass+Identification
        disp('Loading DS 4 - BGlass Identification Data Set')
        fileID = fopen('glass.data');
        format = repmat('%f', [1, 11]);
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(:, 2:end-1); %exclude ID at column 1
        label = C{1,1}(:, end);

    case 5
        % Lymphography Data Set
        % https://archive.ics.uci.edu/ml/datasets/Lymphography
        disp('Loading DS 5 - Lymphography Data Set')
        fileID = fopen('lymphography.data');
        format = repmat('%f', [1, 19]);
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(:, 1:end-1);
        label = C{1,1}(:, end);

    case 6
        % Lung Cancer Data Set
        % https://archive.ics.uci.edu/ml/datasets/Lung+Cancer
        disp('Loading DS 6 - Lung Cancer Data Set')
        fileID = fopen('lung-cancer.data');
        format = repmat('%f', [1, 57]);
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(:, 2:end);
        label = C{1,1}(:, 1); % Attribute 1 is class label

    case 7
        % Multiple Features Data Set
        % https://archive.ics.uci.edu/ml/datasets/Multiple+Features
        disp('Loading DS 7 - Multiple Features Data Set')
        load('mfeat-fac') %216 features
        load('mfeat-fou') %76 features
        load('mfeat-kar') %64 features
        load('mfeat-mor') %6 features
        load('mfeat-pix') %240 features
        load('mfeat-zer') %47 features
        feat = [mfeat_fac,mfeat_fou,mfeat_kar,...
            mfeat_mor,mfeat_pix,mfeat_zer];
        [data_size, ~] = size(feat);
        label = zeros(data_size,1);
        label(1:200,1) = 0;
        label(201:400,1) = 1;
        label(401:600,1) = 2;
        label(601:800,1) = 3;
        label(801:1000,1) = 4;
        label(1001:1200,1) = 5;
        label(1201:1400,1) = 6;
        label(1401:1600,1) = 7;
        label(1601:1800,1) = 8;
        label(1801:2000,1) = 9;

    case 8
        % Statlog (Heart) Data Set
        % https://archive.ics.uci.edu/ml/datasets/Statlog+%28Heart%29
        disp('Loading DS 8 - Statlog (Heart) Data Set')
        fileID = fopen('heart.dat');
        format = repmat('%f', [1, 14]);
        C = textscan(fileID, format, 'Delimiter',' ', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(:, 1:end-1);
        label = C{1,1}(:, end);

    case 9
        % Ionosphere Data Set
        % https://archive.ics.uci.edu/ml/datasets/ionosphere
        % Built in dataset in Matlab
        disp('Loading DS 9 - Ionosphere Data Set')
        load ionosphere ;
        feat = X;
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i=1:Total_Data
            if isequal(Y{i},'g')
                label(i)= 1;
            elseif isequal(Y{i},'b')
                label(i)= 0;
            end
        end

    case 10
        % Iris Data Set
        % https://archive.ics.uci.edu/ml/datasets/iris
        % Built in dataset in Matlab
        disp('Loading DS 10 - Iris Data Set')
        load fisheriris.mat
        feat = meas;
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(species{i},'setosa')
                label(i)= 1;
            elseif isequal(species{i},'versicolor')
                label(i)= 2;
            elseif isequal(species{i},'virginica')
                label(i)= 3;
            end
        end

    case 11
        % Arrhythmia Data Set
        % https://archive.ics.uci.edu/ml/datasets/arrhythmia
        % Built in dataset in Matlab
        disp('Loading DS 11- Arrhythmia Data Set')
        load arrhythmia.mat
        feat = X;
        label = Y;

    case 12
        % Ovarian Data Set
        % Built in dataset in Matlab
        disp('Loading DS 12 - Ovarian Data Set')
        load ovariancancer.mat
        feat = obs;
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(grp{i},'Cancer')
                label(i)= 1;
            elseif isequal(grp{i},'Normal')
                label(i)= 0;
            end
        end

    case 13
        % Echocardiogram Data Set
        % https://archive.ics.uci.edu/ml/datasets/Echocardiogram
        disp('Loading DS 13 - Echocardiogram Data Set')
        fileID = fopen('echocardiogram.data');
        format = [repmat('%s', [1, 13])]; % 13 Row in the table
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        c1 = C{1,1}(1:end,[1:7,9,13]); % Remove meaningless attribute
        c1(51,:) = [];
        j=1;
        for i = 1:132 % Remove unknowmn value
            test = find(strcmp(c1(i,:), '?'));
            if numel(test) == 0
                c2(j,:)=c1(i,:);
                j=j+1;
            else
            end
        end
        for i = 1:61 % Convert character array to numeric array
            for j = 1:8
                feat(i,j) = str2num(c2{i,j});
            end
            label(i,:) = str2num(c2{i,end});
        end

    case 14
        % Haberman's Survival Data Set
        % https://archive.ics.uci.edu/ml/datasets/Haberman%27s+Survival
        disp('Loading DS 14 - Haberman Survival Data Set')
        fileID = fopen('haberman.data');
        format = [repmat('%f', [1, 4])];
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end,1:end-1);
        label = C{1,1}(1:end,end);

    case 15
        % Liver Disorders Data Set
        % https://archive.ics.uci.edu/ml/datasets/Liver+Disorders
        disp('Loading DS 15 - Liver Disorders Data Set')
        fileID = fopen('bupa.data');
        format = [repmat('%f', [1, 7])];
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 1:end-1);
        label = C{1,1}(1:end, end);

    case 16
        % Diabetes Data Set
        % https://www.kaggle.com/uciml/pima-indians-diabetes-database
        % https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv
        disp('Loading DS 16 - Pima Indians Diabetes Data Set')
        C = readmatrix('pima-indians-diabetes.data.csv');
        feat = C(1:end, 1:end-1);
        label = C(1:end, end);

    case 17
        % MONK 1 Problem Data Set
        % https://archive.ics.uci.edu/ml/datasets/MONK's+Problems
        disp('Loading DS 17 - MONK 1 Problem Data Set')
        fileID = fopen('monks-1.train.txt');
        format = [repmat('%f', [1, 7]) '%s'];
        C = textscan(fileID, format, 'EmptyValue', -Inf, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 2:end);
        label = C{1,1}(1:end, 1);

    case 18
        % Connectionist Bench (Sonar, Mines vs. Rocks) Data Set
        % https://archive.ics.uci.edu/ml/datasets/Connectionist+Bench+%28Sonar%2C+Mines+vs.+Rocks%29
        disp('Loading DS 18 - Connectionist Bench (Sonar, Mines vs. Rocks) Data Set')
        fileID = fopen('sonar.all-data');
        format = [repmat('%f', [1, 60]) '%s'];
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1};
        label1 = C{1,2};
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i=1:Total_Data
            if label1{i} == 'M'        % Mines
                label(i,:) = 1;
            else % if label1{i} == 'R' % Rock
                label(i,:) = 0;
            end
        end

    case 19
        % Parkinsons Data Set
        % https://archive.ics.uci.edu/ml/datasets/Parkinsons
        disp('Loading DS 19 - Parkinsons Data Set')
        fileID = fopen('parkinsons.data');
        format = ['%s' repmat('%f', [1, 23])];
        C = textscan(fileID, format, 'Delimiter',',', 'headerlines', 1, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,2}(1:end, 1:end ~= 17);
        label = C{1,2}(1:end, 17);

    case 20
        % Waveform Database Generator (Version 1) Data Set
        % https://archive.ics.uci.edu/ml/datasets/Waveform+Database+Generator+%28Version+1%29
        disp('Loading DS 20 - Waveform Database Generator (Version 1) Data Set')
        fileID = fopen('waveform.data');
        format = [repmat('%f', [1, 22])];
        C = textscan(fileID, format, 'Delimiter',',', 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 1:end-1);
        label = C{1,1}(1:end, end);

    case 21
        % Yeast Data Set
        % https://archive.ics.uci.edu/ml/datasets/Yeast
        disp('Loading DS 21 - Yeast Data Set')
        fileID = fopen('yeast.data');
        format = [ '%s' repmat('%f', [1, 8]) '%s'];
        C = textscan(fileID, format, 'EmptyValue', -Inf, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,2};
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(C{1,3}{i},'CYT')
                label(i)= 1;
            elseif isequal(C{1,3}{i},'ERL')
                label(i)= 2;
            elseif isequal(C{1,3}{i},'EXC')
                label(i)= 3;
            elseif isequal(C{1,3}{i},'ME1')
                label(i)= 4;
            elseif isequal(C{1,3}{i},'ME2')
                label(i)= 5;
            elseif isequal(C{1,3}{i},'ME3')
                label(i)= 6;
            elseif isequal(C{1,3}{i},'MIT')
                label(i)= 7;
            elseif isequal(C{1,3}{i},'NUC')
                label(i)= 8;
            elseif isequal(C{1,3}{i},'POX')
                label(i)= 9;
            elseif isequal(C{1,3}{i},'VAC')
                label(i)= 10;
            end
        end

    case 22
        % Blood Transfusion Service Center Data Set
        % https://archive.ics.uci.edu/ml/datasets/Blood+Transfusion+Service+Center
        disp('Loading DS 22 - Blood Transfusion Service Center Data Set')
        fileID = fopen('transfusion.data');
        format = [repmat('%f', [1, 5])];
        C = textscan(fileID, format, 'Delimiter',',', 'headerlines', 1, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 1:end-1);
        label = C{1,1}(1:end, 5);

    case 23
        % Wine Data Set
        % https://archive.ics.uci.edu/ml/datasets/Wine
        disp('Loading DS 23 - Wine Data Set')
        fileID = fopen('wine.data');
        format = [repmat('%f', [1, 14])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 2:end);
        label = C{1,1}(1:end, 1);

    case 24
        % Maternal Health Risk Data Set
        % https://archive.ics.uci.edu/ml/datasets/Maternal+Health+Risk+Data+Set
        disp('Loading DS 24 - Maternal Health Risk Data Set Data Set')
        fileID = fopen('Maternal Health Risk Data Set.csv');
        format = [repmat('%f', [1, 6]) '%s'];
        C = textscan(fileID, format, 'Delimiter', ',' , 'headerlines', 1, 'CollectOutput', 1);
        fclose(fileID);
        a=unique(C{1,2});
        feat = C{1,1};
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(C{1,2}{i},'low risk')
                label(i)= 1;
            elseif isequal(C{1,2}{i},'mid risk')
                label(i)= 2;
            elseif isequal(C{1,2}{i},'high risk')
                label(i)= 3;
            end
        end

    case 25
        % Zoo Data Set
        % https://archive.ics.uci.edu/ml/datasets/Zoo
        disp('Loading DS 25 - Zoo Data Set')
        fileID = fopen('zoo.data');
        format = ['%s' repmat('%f', [1, 17])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,2}(1:end, 1:end-1);
        label = C{1,2}(1:end, end);

    case 26
        % ILPD (Indian Liver Patient Dataset) Data Set
        % https://archive.ics.uci.edu/ml/datasets/ILPD+%28Indian+Liver+Patient+Dataset%29
        disp('Loading DS 26 - ILPD (Indian Liver Patient Dataset) Data Set')
        fileID = fopen('Indian Liver Patient Dataset (ILPD).csv');
        format = ['%f%s' repmat('%f', [1, 9])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'CollectOutput', 1);
        fclose(fileID);
        feat = [C{1,1} C{1,3}(1:end, 1:end-1)];
        label = C{1,3}(1:end, end);

    case 27
        % Semeion Handwritten Digit Data Set
        % https://archive.ics.uci.edu/ml/datasets/Semeion+Handwritten+Digit
        disp('Loading DS 27 - Semeion Handwritten Digit Data Set')
        fileID = fopen('semeion.data');
        format = [repmat('%f', [1, 266])];
        C = textscan(fileID, format, 'EmptyValue', -Inf, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 1:end-10);
        [~,label]=max(C{1,1}(1:end, 257:end),[],2); % Find '1' column value in every row

    case 28
        % Letter Recognition Data Set
        % https://archive.ics.uci.edu/ml/datasets/Letter+Recognition
        disp('Loading DS 28 - Letter Recognition Data Set')
        fileID = fopen('letter-recognition.data');
        format = ['%s' repmat('%f', [1, 16])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,2};
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            label(i) = double(C{1,1}{i})-64;
        end

    case 29
        % Balance Scale Data Set
        % https://archive.ics.uci.edu/ml/datasets/Balance+Scale
        disp('Loading DS 29 - Balance Scale Data Set')
        fileID = fopen('balance-scale.data');
        format = ['%s' repmat('%f', [1, 4])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,2};
        [Total_Data, ~] = size(feat);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(C{1,1}{i},'B')
                label(i)= 1;
            elseif isequal(C{1,1}{i},'L')
                label(i)= 2;
            elseif isequal(C{1,1}{i},'R')
                label(i)= 3;
            end
        end

    case 30
        % Climate Model Simulation Crashes Data Set
        % https://archive.ics.uci.edu/ml/datasets/Climate+Model+Simulation+Crashes
        disp('Loading DS 30 - Climate Model Simulation Crashes Data Set')
        fileID = fopen('pop_failures.dat');
        format = [repmat('%f', [1, 21])];
        C = textscan(fileID, format, 'EmptyValue', -Inf, 'headerlines', 1, 'CollectOutput', 1);
        fclose(fileID);
        feat = C{1,1}(1:end, 3:end-1);
        label = C{1,1}(1:end, end);

    case 31
        % DARWIN Data Set
        % https://archive.ics.uci.edu/dataset/732/darwin
        disp('Loading DS 31 - Darwin Data Set')
        C = readtable('DARWIN.csv'); % Stores data in a table
        feat = table2array(C(1:end, 2:end-1));
        [Total_Data, ~] = size(feat);
        label_Temp = C(1:end, end);
        label = zeros(Total_Data,1);
        for i = 1:Total_Data
            if isequal(label_Temp{i, 1}, {'P'})
                label(i) = 1;
            elseif isequal(label_Temp{i, 1}, {'H'})
                label(i) = 2;
            end
        end

    case 32
        % Person Classification Gait Data Set
        % https://archive.ics.uci.edu/dataset/561/person+classification+gait+data
        disp('Loading DS 32 - Person Classification Gait Data Set')
        filename = "PersonGaitDataSet.mat";
        myVars = {"X","Y"};
        S = load(filename,myVars{:});
        feat = S.X;
        label = S.Y;

    case 33
        % Gastrointestinal Lesions in Regular Colonoscopy Data Set
        % https://archive.ics.uci.edu/dataset/408/gastrointestinal+lesions+in+regular+colonoscopy
        disp('Loading DS 33 - Gastrointestinal Lesions in Regular Colonoscopy Data Set')
        fileID = fopen('gastrointestinal+lesions+in+regular+colonoscopy.txt');
        format = [repmat('%f', [1, 152])];
        C = textscan(fileID, format, 'Delimiter', ',' , 'headerlines', 1, 'CollectOutput', 1);
        fclose(fileID);
        feat = (C{1,1}(3:end, 1:end)).';
        label = (C{1,1}(1, 1:end)).';

    case 34
        % Parkinson's Disease Classification Data Set
        % https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification
        disp('Loading DS 34 - Parkinsons Disease classification Data Set')
        C = readtable('pd_speech_features.csv'); % Stores data in a table
        feat = table2array(C(1:end, 3:end-1));
        label = table2array(C(1:end, end));

    case 35
        % TUNADROMD Data Set
        % https://archive.ics.uci.edu/dataset/813/tunadromd
        disp('Loading DS 35 - TUNADROMD Data Set')
        C = readtable('TUANDROMD.csv'); % Stores data in a table
        feat = table2array(C(1:end, 1:end-1));
        label = table2array(C(1:end, end));

    case 36
        % Ultrasonic flowmeter diagnostics (Meter C and D)
        % https://archive.ics.uci.edu/dataset/433/ultrasonic+flowmeter+diagnostics
        disp('Loading DS 36 - Ultrasonic flowmeter diagnostics Data Set (Meter C and D)')
        % load('Meter A')
        % load('Meter B')
        load('Meter C')
        load('Meter D')
        C = [Meter_C; Meter_D];
        feat = (C(1:end, 1:end-1));
        label = (C(1:end, end));

    case 37
        disp('Loading DS 37 - Network Intrusion Detection Data Set')

        T = readtable('network_data.csv');   % or 'Train_data.csv'

        % Labels: "Normal"/"Abnormal" -> 0/1
        y_str = string(T{:, end});
        label = double(y_str == "Abnormal");
        label = label(:);                   % ensure column vector

        % Features table (all columns except last)
        Xtbl = T(:, 1:end-1);

        % Fast path: if all features numeric/logical, grab matrix directly
        if all(varfun(@(c)isnumeric(c)||islogical(c), Xtbl, 'OutputFormat','uniform'))
            feat = Xtbl{:,:};
        else
            % One-hot encode non-numeric columns
            vars  = Xtbl.Properties.VariableNames;
            Xcols = cell(1, numel(vars));
            for k = 1:numel(vars)
                col = Xtbl.(vars{k});
                if isnumeric(col) || islogical(col)
                    Xcols{k} = double(col(:));
                else
                    c  = categorical(col);
                    Xcols{k} = dummyvar(c);         % one-hot (use onehotencode if you prefer)
                end
            end
            feat = cat(2, Xcols{:});
        end

        % Impute any NaNs by column mean (simple, effective)
        nanmask = isnan(feat);
        if any(nanmask, 'all')
            mu = mean(feat, 'omitnan');
            [r,c] = find(nanmask);
            for t = 1:numel(r)
                feat(r(t), c(t)) = mu(c(t));
            end
        end


end
end
























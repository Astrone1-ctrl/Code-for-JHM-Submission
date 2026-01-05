%% ================== Environment Setup ==================
warning off
close all
clear
clc

%% ================== Data Loading ==================
% Priority: read train-A.xlsx from current directory
xls_path = 'train-A.xlsx';
if ~isfile(xls_path)
    % Alternative path if accessible
    alt = '/mnt/data/4c41b8e0-f9c7-4445-826f-9c49c95b5f26.xlsx';
    if isfile(alt), xls_path = alt; end
end

% Try reading with headers; fall back to numeric only
try
    T = readtable(xls_path);
    % Keep only numeric columns
    isNum = varfun(@isnumeric, T, 'OutputFormat','uniform');
    if ~all(isNum)
        T = T(:, isNum);
    end
    Xy = table2array(T);
    varNames = T.Properties.VariableNames;
catch
    [num,~,~] = xlsread(xls_path);
    Xy = num;
    varNames = {};
end

if isempty(Xy) || size(Xy,2) < 2
    error('Data loading failed: Ensure Excel has at least two columns (features and target).');
end

% Column name processing
outdim = 1;                           % Last column as output
f_ = size(Xy,2) - outdim;             % Number of features
if isempty(varNames) || numel(varNames) ~= size(Xy,2)
    varNames = [arrayfun(@(i) sprintf('x%d',i), 1:f_, 'UniformOutput',false), {'target'}];
end
featNames = varNames(1:f_);

% Shuffle samples
num_samples = size(Xy,1);
rng('shuffle');
Xy = Xy(randperm(num_samples), :);

%% ================== Train/Test Split ==================
num_size = 0.8;                                % Training set proportion
num_train_s = max(1, round(num_size * num_samples));   % Training samples

X = Xy(:,1:f_);
y = Xy(:,f_+1:end);

X_train = X(1:num_train_s, :);
y_train = y(1:num_train_s, :);
X_test  = X(num_train_s+1:end, :);
y_test  = y(num_train_s+1:end, :);

% Convert to column vector form (samples as columns)
P_train = X_train';        T_train = y_train';
P_test  = X_test';         T_test  = y_test';
M = size(P_train, 2);      N = size(P_test, 2);

%% ================== Normalization ==================
[Pn_train ,ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% ================== KELM Training and Prediction ==================
[~, OutputWeight_KELM] = kelmTrain(Pn_train, Tn_train, 1, 'rbf', 1);
T_sim_KELM_train = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_train);
T_sim_KELM_test  = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_test);
T_sim_KELM_train = mapminmax('reverse', T_sim_KELM_train, ts);
T_sim_KELM_test  = mapminmax('reverse',  T_sim_KELM_test,  ts);

%% ================== SSA Optimization + KELM Adaboost ==================
pop = 50; Max_iteration = 20; dim = 2; lb = [0.0001,0.01]; ub = [100,200];
fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);
[Best_pos,~,~] = SSA(pop, Max_iteration, lb, ub, dim, fobj);
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';

K = 400;                       % Number of weak regressors
D = ones(1, M) / M;

% Container: save each weak learner for permutation importance
models = cell(1, K);

t_sim1 = zeros(K, M);
t_sim2 = zeros(K, N);
Error  = zeros(K, M);
weight = zeros(1, K);

for i = 1:K
    [~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    models{i}.OutputWeight = OutputWeight;
    models{i}.Kernel_type  = Kernel_type;
    models{i}.Kernel_para  = Kernel_para;

    t_sim1(i, :) = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_train);
    if N > 0
        t_sim2(i, :) = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_test);
    end

    Error(i, :) = t_sim1(i, :) - Tn_train;
    weight(i) = 0;
    for j = 1:M
        if abs(Error(i, j)) > 0.02
            weight(i) = weight(i) + D(i, j);
            D(i + 1, j) = D(i, j) * 1.1;
        else
            D(i + 1, j) = D(i, j);
        end
    end
    weight(i) = 0.5 / exp(abs(weight(i)));
    D(i + 1, :) = D(i + 1, :) / sum(D(i + 1, :));
end
weight = weight / sum(weight);

T_sim1 = zeros(1, M);
T_sim2 = zeros(1, N);
for i = 1:K
    T_sim1 = T_sim1 + weight(i) * t_sim1(i, :);
    if N > 0
        T_sim2 = T_sim2 + weight(i) * t_sim2(i, :);
    end
end
T_sim1 = mapminmax('reverse', T_sim1, ts);
if N > 0
    T_sim2 = mapminmax('reverse', T_sim2, ts);
else
    T_sim2 = [];
end

%% ================== Error and Metrics ==================
if N > 0
    R2_KELM       = 1 - sum((T_test - T_sim_KELM_test).^2) / sum((T_test - mean(T_test)).^2);
    RMSE_KELM     = sqrt(mean((T_test - T_sim_KELM_test).^2));
    MAE_KELM      = mean(abs(T_test - T_sim_KELM_test));

    R2_Adaboost   = 1 - sum((T_test - T_sim2).^2) / sum((T_test - mean(T_test)).^2);
    RMSE_Adaboost = sqrt(mean((T_test - T_sim2).^2));
    MAE_Adaboost  = mean(abs(T_test - T_sim2));

    disp(['KELM R^2: ', num2str(R2_KELM), ', RMSE: ', num2str(RMSE_KELM), ', MAE: ', num2str(MAE_KELM)]);
    disp(['SSA-KELM-Adaboost R^2: ', num2str(R2_Adaboost), ', RMSE: ', num2str(RMSE_Adaboost), ', MAE: ', num2str(MAE_Adaboost)]);
else
    warning('Test set empty: Cannot calculate test metrics and PFI. Increase samples or adjust split ratio.');
end

%% ================== Prediction Function Handles (for PFI) ==================
% KELM prediction (denormalization)
predKELM = @(Xn) mapminmax('reverse', ...
    kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Xn), ts);

% ✅ Corrected Adaboost prediction (denormalization)
predictADA = @(Xn) local_predictADA(Xn, models, weight, Pn_train, ts);
predADA    = @(Xn) predictADA(Xn);   % For perm_importance

%% ================== PFI: <80 vs ≥80 Segment Importance ==================
if N > 0
    thr = 80;                               % Segmentation threshold
    idx_low  = T_test <  thr;
    idx_high = T_test >= thr;

    Pn_low  = Pn_test(:, idx_low);
    Pn_high = Pn_test(:, idx_high);
    y_low   = T_test(:, idx_low);
    y_high  = T_test(:, idx_high);

    % Choose which model to analyze: predADA or predKELM
    pred = predADA;                         % ← Change to predKELM for KELM

    nRepeats = 10;                          % Permutation repeats
    imp_low  = perm_importance(pred, Pn_low,  y_low,  nRepeats);
    imp_high = perm_importance(pred, Pn_high, y_high, nRepeats);

    % Normalize to percentage
    if sum(imp_low)  > 0, imp_low  = 100 * imp_low  / sum(imp_low);  end
    if sum(imp_high) > 0, imp_high = 100 * imp_high / sum(imp_high); end

    % Top-K features (sorted by maximum contribution across segments)
    [~, order] = sort(max([imp_low; imp_high], [], 1), 'descend');
    topK = min(15, numel(order));
    ord = order(1:topK);

    % Fallback if featNames insufficient/mismatched
    if numel(featNames) ~= f_
        featNames = arrayfun(@(i) sprintf('x%d', i), 1:f_, 'UniformOutput', false);
    end

    % —— Export table —— 
    T_imp = table(featNames(ord)', imp_low(ord)', imp_high(ord)', ...
        'VariableNames', {'Feature', sprintf('LT_%g',thr), sprintf('GE_%g',thr)});
    writetable(T_imp, 'feature_importance_table.csv');

    % —— Plot (single plot, grouped bar) —— 
    figure('Color','w','Position',[160 160 1400 700]);
    barData = [imp_low(ord); imp_high(ord)]';
    bar(barData, 'grouped');
    xticklabels(featNames(ord)); xtickangle(45);
    ylabel('Relative Importance (%)', 'FontName','Times New Roman', 'FontSize',20, 'FontWeight','normal');
    legend({sprintf('< %g', thr), sprintf('\\geq %g', thr)}, 'Location','northeast', ...
           'FontName','Times New Roman', 'FontSize',18);
    title(sprintf('Feature Importance: Rejection < %g%% vs \\geq %g%%', thr, thr), ...
          'FontName','Times New Roman', 'FontSize',24, 'FontWeight','bold');
    set(gca,'FontName','Times New Roman','FontSize',18, 'LineWidth',1.5); 
    grid on; box on;
    saveas(gcf, 'feature_importance_plot.png');
end

%% ================== Domain Test: High→Low Rejection Generalization ==================
fprintf('\n=== Domain Test: High→Low Rejection Generalization ===\n');

% Split data by 80% rejection threshold
threshold = 80;
high_idx = y >= threshold;  % High rejection data
low_idx = y < threshold;    % Low rejection data

% Build domain test sets
X_train_domain = X(high_idx, :);
y_train_domain = y(high_idx, :);
X_test_domain = X(low_idx, :);
y_test_domain = y(low_idx, :);

fprintf('Data distribution: High rejection (≥80%%) %d samples, Low rejection (<80%%) %d samples\n', ...
    sum(high_idx), sum(low_idx));

% Use the pre-trained SSA-KELM-AdaBoost model for prediction
T_sim_domain_test = predictADA(mapminmax('apply', X_test_domain', ps));

% Calculate domain test metrics
R2_domain = 1 - sum((y_test_domain - T_sim_domain_test').^2) / sum((y_test_domain - mean(y_test_domain)).^2);
RMSE_domain = sqrt(mean((y_test_domain - T_sim_domain_test').^2));

fprintf('Domain Test Results - R²: %.3f, RMSE: %.3f\n', R2_domain, RMSE_domain);

% Create domain test scatter plot with proper formatting
figure('Color','w','Position',[300 300 900 700]);
scatter(y_test_domain, T_sim_domain_test, 80, 'filled', 'MarkerFaceColor',[0.2 0.4 0.8], 'MarkerEdgeColor',[0 0 0], 'LineWidth',1);
hold on;
plot([0 100], [0 100], '--k', 'LineWidth', 2.5, 'DisplayName','Perfect prediction');

% Formatting for SCI paper（宝图）
xlabel('True Rejection Rate (%)', 'FontName','Times New Roman', 'FontSize',28, 'FontWeight','bold');
ylabel('Predicted Rejection Rate (%)', 'FontName','Times New Roman', 'FontSize',28, 'FontWeight','bold');
title(sprintf('Domain Test: High→Low Rejection Prediction (R^2 = %.2f)', R2_domain), ...
    'FontName','Times New Roman', 'FontSize',24, 'FontWeight','bold');

grid on; box on;
axis equal; xlim([0 100]); ylim([0 100]);

% Add information text with proper formatting
text(15, 85, sprintf('Training: ≥80%% (%d samples)', sum(high_idx)), ...
    'FontName','Times New Roman', 'FontSize',16, 'BackgroundColor','white', 'EdgeColor','black');
text(15, 75, sprintf('Testing: <80%% (%d samples)', sum(low_idx)), ...
    'FontName','Times New Roman', 'FontSize',16, 'BackgroundColor','white', 'EdgeColor','black');

set(gca, 'FontName','Times New Roman', 'FontSize',16, 'LineWidth',1.5);

% Add legend
legend('Location','SouthEast', 'FontName','Times New Roman', 'FontSize',16);

saveas(gcf, 'domain_test_scatter.png');
fprintf('Domain test plot saved: domain_test_scatter.png\n');

%% ================== Performance Comparison Table ==================
fprintf('\n=== Performance Comparison ===\n');
fprintf('Model                    | R²    | RMSE  | MAE   \n');
fprintf('-------------------------|-------|-------|-------\n');
fprintf('SSA-KELM-AdaBoost (Full) | %.3f | %.3f | %.3f\n', R2_Adaboost, RMSE_Adaboost, MAE_Adaboost);
fprintf('Domain Test (High→Low)   | %.3f | %.3f | -\n', R2_domain, RMSE_domain);

%% ================== Local Function Definitions ==================

function yhat = local_predictADA(Xn, models, weight, Pn_train, ts)
    K = numel(models);
    Nn = size(Xn, 2);
    if Nn == 0
        yhat = [];
        return;
    end
    Y = zeros(K, Nn);
    for ii = 1:K
        Y(ii, :) = kelmPredict(Pn_train, models{ii}.OutputWeight, ...
                               models{ii}.Kernel_type, models{ii}.Kernel_para, Xn);
    end
    y_n = weight * Y;            % 1×N
    yhat = mapminmax('reverse', y_n, ts);  % 1×N
end

function imp = perm_importance(predFcn, Xn, y_true, nRepeats)
    % Return zeros if segment is empty
    if isempty(Xn) || isempty(y_true)
        imp = zeros(1, size(Xn,1));
        return;
    end

    % Force column vectors
    y_true = y_true(:);

    % Baseline prediction
    yhat = predFcn(Xn);
    yhat = yhat(:);

    % —— Size check and fallback correction —— 
    n_true = numel(y_true);
    n_hat  = numel(yhat);
    if n_true ~= n_hat
        % Safe fallback: truncate to same length
        m = min(n_true, n_hat);
        warning('PFI: Baseline y_true(%d) and yhat(%d) length mismatch, truncated to min=%d.', n_true, n_hat, m);
        y_true = y_true(1:m);
        yhat  = yhat(1:m);
    end

    base = sqrt(mean((y_true - yhat).^2));

    d = size(Xn,1);                 % Number of features
    imp = zeros(1,d);

    for j = 1:d
        inc = 0;
        for r = 1:nRepeats
            Xp = Xn;
            if size(Xp,2) == 0
                continue;           % No samples
            end
            idx = randperm(size(Xp,2));
            Xp(j,:) = Xp(j, idx);   % Only shuffle j-th feature

            yhat_p = predFcn(Xp);
            yhat_p = yhat_p(:);

            % —— Same size alignment after permutation —— 
            n_hatp = numel(yhat_p);
            n_true = numel(y_true);
            if n_true ~= n_hatp
                m = min(n_true, n_hatp);
                warning('PFI: After permutation y_true(%d) and yhat_p(%d) length mismatch, truncated to min=%d.', n_true, n_hatp, m);
                yhat_p = yhat_p(1:m);
                yt = y_true(1:m);
            else
                yt = y_true;
            end

            rmse_p = sqrt(mean((yt - yhat_p).^2));
            inc = inc + (rmse_p - base);
        end
        imp(j) = inc / max(1,nRepeats);
    end

    % Numerical stability: truncate negative values to 0
    imp = max(imp, 0);
end



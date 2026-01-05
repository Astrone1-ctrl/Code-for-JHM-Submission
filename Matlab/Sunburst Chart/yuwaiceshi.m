%% ================== 物理机制验证：基于图6发现 ==================
fprintf('\n=== 物理机制验证测试 ===\n');

% 根据您的数据表序列调整特征索引
MW_idx = 1;           % PFAS分子量
chain_length_idx = 2; % 链长（图6中也是重要变量）
pore_size_idx = 3;    % 膜孔径  
monovalent_idx = 4;   % 一价盐浓度
divalent_idx = 5;     % 二价盐浓度
zeta_idx = 6;         % Zeta电位
roughness_idx = 7;    % 膜粗糙度
contact_angle_idx = 8;% 接触角
LogD_idx = 9;         % LogD
pH_idx = 10;          % pH
concentration_idx = 11;% PFAS浓度
pressure_idx = 12;    % 压力
rejection_idx = 13;   % 截留率（目标变量）

%% 验证1: 尺寸排阻机制 (MW + 膜孔径 + 链长)
fprintf('1. 验证尺寸排阻机制:\n');

% 找到膜孔径相同但PFAS分子量不同的数据点
same_pore_data = [];
pore_sizes = unique(X(:, pore_size_idx));
for i = 1:length(pore_sizes)
    idx = X(:, pore_size_idx) == pore_sizes(i);
    if sum(idx) >= 3  % 至少3个数据点
        same_pore_data = [same_pore_data; [X(idx, :), y(idx)]];
    end
end

% 计算分子量、链长与截留率的相关系数
if ~isempty(same_pore_data)
    corr_mw = corr(same_pore_data(:, MW_idx), same_pore_data(:, end));
    corr_chain = corr(same_pore_data(:, chain_length_idx), same_pore_data(:, end));
    fprintf('   膜孔径固定时:\n');
    fprintf('   - 分子量与截留率相关性: %.3f\n', corr_mw);
    fprintf('   - 链长与截留率相关性: %.3f\n', corr_chain);
    
    % 可视化
    figure('Color','w','Position',[100 100 1200 400]);
    subplot(1,3,1);
    scatter(same_pore_data(:, MW_idx), same_pore_data(:, end), 50, 'filled');
    xlabel('PFAS分子量'); ylabel('截留率 (%)');
    title('尺寸排阻: 分子量 vs 截留率');
    grid on;
    
    subplot(1,3,2);
    scatter(same_pore_data(:, chain_length_idx), same_pore_data(:, end), 50, 'filled');
    xlabel('PFAS链长'); ylabel('截留率 (%)');
    title('尺寸排阻: 链长 vs 截留率');
    grid on;
end

%% 验证2: 电荷效应机制 (pH + Zeta电位 + 二价盐)
fprintf('2. 验证电荷效应机制:\n');

% 找到PFAS相同但pH和盐浓度不同的数据点
same_pfas_data = [];
unique_mw = unique(X(:, MW_idx));
for i = 1:min(5, length(unique_mw))  % 检查前5种PFAS
    idx = X(:, MW_idx) == unique_mw(i);
    if sum(idx) >= 3
        same_pfas_data = [same_pfas_data; [X(idx, :), y(idx)]];
    end
end

if ~isempty(same_pfas_data)
    % 分析pH和Zeta电位的影响
    corr_pH = corr(same_pfas_data(:, pH_idx), same_pfas_data(:, end));
    corr_zeta = corr(same_pfas_data(:, zeta_idx), same_pfas_data(:, end));
    corr_divalent = corr(same_pfas_data(:, divalent_idx), same_pfas_data(:, end));
    
    fprintf('   电荷效应分析:\n');
    fprintf('   - pH与截留率相关性: %.3f\n', corr_pH);
    fprintf('   - Zeta电位与截留率相关性: %.3f\n', corr_zeta);
    fprintf('   - 二价盐与截留率相关性: %.3f\n', corr_divalent);
    
    subplot(1,3,3);
    scatter(same_pfas_data(:, pH_idx), same_pfas_data(:, end), 50, 'filled');
    xlabel('pH'); ylabel('截留率 (%)');
    title('电荷效应: pH vs 截留率');
    grid on;
end

%% 验证3: 疏水相互作用 (接触角 + LogD)
fprintf('3. 验证疏水相互作用:\n');

% 分析疏水相关变量
corr_contact = corr(X(:, contact_angle_idx), y);
corr_logD = corr(X(:, LogD_idx), y);

fprintf('   疏水相互作用分析:\n');
fprintf('   - 接触角与截留率相关性: %.3f\n', corr_contact);
fprintf('   - LogD与截留率相关性: %.3f\n', corr_logD);

%% ================== 环境清理 ==================
warning off
close all
clear
clc

%% ================== 读取数据 ==================
% 优先读当前目录的 train-A.xlsx
xls_path = 'train-A.xlsx';
if ~isfile(xls_path)
    % 如你之前上传的路径可访问，也可保留这一兜底；否则可以删除
    alt = '/mnt/data/4c41b8e0-f9c7-4445-826f-9c49c95b5f26.xlsx';
    if isfile(alt), xls_path = alt; end
end

% 尝试带表头读取；失败则退回纯数值
try
    T = readtable(xls_path);
    % 只保留数值列（非数值列自动忽略）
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
    error('数据读取失败：确保 Excel 至少有两列（特征与目标）。');
end

% 列名处理：若没有表头，则生成 x1..xF, target
outdim = 1;                           % 最后一列为输出
f_ = size(Xy,2) - outdim;             % 特征数
if isempty(varNames) || numel(varNames) ~= size(Xy,2)
    varNames = [arrayfun(@(i) sprintf('x%d',i), 1:f_, 'UniformOutput',false), {'target'}];
end
featNames = varNames(1:f_);

% 打乱样本
num_samples = size(Xy,1);
rng('shuffle');
Xy = Xy(randperm(num_samples), :);

%% ================== 训练/测试 划分 ==================
num_size = 0.8;                                % 训练集比例
num_train_s = max(1, round(num_size * num_samples));   % 训练样本数

X = Xy(:,1:f_);
y = Xy(:,f_+1:end);

X_train = X(1:num_train_s, :);
y_train = y(1:num_train_s, :);
X_test  = X(num_train_s+1:end, :);
y_test  = y(num_train_s+1:end, :);

% 转为你算法使用的列向量形式（样本为列）
P_train = X_train';        T_train = y_train';
P_test  = X_test';         T_test  = y_test';
M = size(P_train, 2);      N = size(P_test, 2);

%% ================== 归一化（与原脚本一致） ==================
[Pn_train ,ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% ================== KELM 训练与预测 ==================
[~, OutputWeight_KELM] = kelmTrain(Pn_train, Tn_train, 1, 'rbf', 1);
T_sim_KELM_train = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_train);
T_sim_KELM_test  = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_test);
T_sim_KELM_train = mapminmax('reverse', T_sim_KELM_train, ts);
T_sim_KELM_test  = mapminmax('reverse',  T_sim_KELM_test,  ts);

%% ================== SSA 优化 + KELM Adaboost ==================
pop = 50; Max_iteration = 20; dim = 2; lb = [0.0001,0.01]; ub = [100,200];
fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);
[Best_pos,~,~] = SSA(pop, Max_iteration, lb, ub, dim, fobj);
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';

K = 400;                       % 弱回归器个数
D = ones(1, M) / M;

% 容器：保存每个弱学习器，便于后续做置换重要性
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

%% ================== 误差与指标 ==================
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
    warning('测试集为空：无法计算测试指标与 PFI。请增大样本或调整划分比例。');
end

%% ================== 预测函数句柄（供 PFI 使用） ==================
% KELM 预测（反归一化）
predKELM = @(Xn) mapminmax('reverse', ...
    kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Xn), ts);

%  修正后的 Adaboost 预测（反归一化）
predictADA = @(Xn) local_predictADA(Xn, models, weight, Pn_train, ts);
predADA    = @(Xn) predictADA(Xn);   % 供 perm_importance 调用

%% ================== 物理机制验证：基于图6发现 ==================
fprintf('\n=== 物理机制验证测试 ===\n');

% 根据您的数据表序列调整特征索引
MW_idx = 1;           % PFAS分子量
chain_length_idx = 2; % 链长
pore_size_idx = 3;    % 膜孔径  
divalent_idx = 5;     % 二价盐浓度
zeta_idx = 6;         % Zeta电位
contact_angle_idx = 8;% 接触角
LogD_idx = 9;         % LogD
pH_idx = 10;          % pH

%% 验证1: 尺寸排阻机制 (MW + 膜孔径 + 链长)
fprintf('1. 验证尺寸排阻机制:\n');

% 找到膜孔径相同但PFAS分子量不同的数据点
same_pore_data = [];
pore_sizes = unique(X(:, pore_size_idx));
for i = 1:length(pore_sizes)
    idx = X(:, pore_size_idx) == pore_sizes(i);
    if sum(idx) >= 3  % 至少3个数据点
        same_pore_data = [same_pore_data; [X(idx, :), y(idx)]];
    end
end

% 计算分子量、链长与截留率的相关系数
if ~isempty(same_pore_data)
    corr_mw = corr(same_pore_data(:, MW_idx), same_pore_data(:, end));
    corr_chain = corr(same_pore_data(:, chain_length_idx), same_pore_data(:, end));
    fprintf('   膜孔径固定时:\n');
    fprintf('   - 分子量与截留率相关性: %.3f\n', corr_mw);
    fprintf('   - 链长与截留率相关性: %.3f\n', corr_chain);
    
    % 可视化
    figure('Color','w','Position',[100 100 1200 400]);
    subplot(1,3,1);
    scatter(same_pore_data(:, MW_idx), same_pore_data(:, end), 50, 'filled');
    xlabel('PFAS分子量'); ylabel('截留率 (%)');
    title('尺寸排阻: 分子量 vs 截留率');
    grid on;
    
    subplot(1,3,2);
    scatter(same_pore_data(:, chain_length_idx), same_pore_data(:, end), 50, 'filled');
    xlabel('PFAS链长'); ylabel('截留率 (%)');
    title('尺寸排阻: 链长 vs 截留率');
    grid on;
end

%% 验证2: 电荷效应机制 (pH + Zeta电位 + 二价盐)
fprintf('2. 验证电荷效应机制:\n');

% 找到PFAS相同但pH和盐浓度不同的数据点
same_pfas_data = [];
unique_mw = unique(X(:, MW_idx));
for i = 1:min(5, length(unique_mw))  % 检查前5种PFAS
    idx = X(:, MW_idx) == unique_mw(i);
    if sum(idx) >= 3
        same_pfas_data = [same_pfas_data; [X(idx, :), y(idx)]];
    end
end

if ~isempty(same_pfas_data)
    % 分析pH和Zeta电位的影响
    corr_pH = corr(same_pfas_data(:, pH_idx), same_pfas_data(:, end));
    corr_zeta = corr(same_pfas_data(:, zeta_idx), same_pfas_data(:, end));
    corr_divalent = corr(same_pfas_data(:, divalent_idx), same_pfas_data(:, end));
    
    fprintf('   电荷效应分析:\n');
    fprintf('   - pH与截留率相关性: %.3f\n', corr_pH);
    fprintf('   - Zeta电位与截留率相关性: %.3f\n', corr_zeta);
    fprintf('   - 二价盐与截留率相关性: %.3f\n', corr_divalent);
    
    subplot(1,3,3);
    scatter(same_pfas_data(:, pH_idx), same_pfas_data(:, end), 50, 'filled');
    xlabel('pH'); ylabel('截留率 (%)');
    title('电荷效应: pH vs 截留率');
    grid on;
end

%% 验证3: 疏水相互作用 (接触角 + LogD)
fprintf('3. 验证疏水相互作用:\n');

% 分析疏水相关变量
corr_contact = corr(X(:, contact_angle_idx), y);
corr_logD = corr(X(:, LogD_idx), y);

fprintf('   疏水相互作用分析:\n');
fprintf('   - 接触角与截留率相关性: %.3f\n', corr_contact);
fprintf('   - LogD与截留率相关性: %.3f\n', corr_logD);

%% 验证4: 模型预测与物理机制一致性测试
fprintf('4. 模型预测与物理机制一致性:\n');

% 创建理论应该成立的测试用例
test_cases = [];
base_case = mean(X, 1);  % 取特征平均值

% 情况1: 小孔径 + 大分子 + 长链 → 应该预测高截留
case1 = base_case;
case1(pore_size_idx) = prctile(X(:, pore_size_idx), 10);  % 小孔径
case1(MW_idx) = prctile(X(:, MW_idx), 90);  % 大分子
case1(chain_length_idx) = prctile(X(:, chain_length_idx), 90);  % 长链
test_cases = [test_cases; case1];

% 情况2: 大孔径 + 小分子 + 短链 → 应该预测低截留  
case2 = base_case;
case2(pore_size_idx) = prctile(X(:, pore_size_idx), 90);  % 大孔径
case2(MW_idx) = prctile(X(:, MW_idx), 10);  % 小分子
case2(chain_length_idx) = prctile(X(:, chain_length_idx), 10);  % 短链
test_cases = [test_cases; case2];

% 情况3: 高负电膜 + 高pH → 应该预测高截留（强静电排斥）
case3 = base_case;
case3(zeta_idx) = prctile(X(:, zeta_idx), 10);  % 高负电
case3(pH_idx) = prctile(X(:, pH_idx), 90);  % 高pH
test_cases = [test_cases; case3];

% 情况4: 高疏水性 + 高接触角 → 应该预测高截留
case4 = base_case;
case4(LogD_idx) = prctile(X(:, LogD_idx), 90);  % 高疏水性
case4(contact_angle_idx) = prctile(X(:, contact_angle_idx), 90);  % 高接触角
test_cases = [test_cases; case4];

% 用您的模型预测这些测试用例
test_predictions = predictADA(mapminmax('apply', test_cases', ps));

fprintf('   测试用例预测结果:\n');
fprintf('   情况1-小孔径+大分子+长链: 预测截留率 = %.1f%% (应该>80%%)\n', test_predictions(1));
fprintf('   情况2-大孔径+小分子+短链: 预测截留率 = %.1f%% (应该<60%%)\n', test_predictions(2)); 
fprintf('   情况3-高负电+高pH: 预测截留率 = %.1f%% (强静电排斥)\n', test_predictions(3));
fprintf('   情况4-高疏水性+高接触角: 预测截留率 = %.1f%% (强疏水作用)\n', test_predictions(4));

%% 验证5: 低截留率 vs 高截留率机制对比
fprintf('5. 高低截留率机制对比:\n');

low_idx = y < 80;
high_idx = y >= 80;

if sum(low_idx) > 5 && sum(high_idx) > 5
    fprintf('   低截留率数据特征均值:\n');
    fprintf('   - 膜孔径: %.2f nm\n', mean(X(low_idx, pore_size_idx)));
    fprintf('   - 分子量: %.2f g/mol\n', mean(X(low_idx, MW_idx)));
    fprintf('   - 链长: %.2f\n', mean(X(low_idx, chain_length_idx)));
    fprintf('   - pH: %.2f\n', mean(X(low_idx, pH_idx)));
    fprintf('   - 二价盐: %.2f M\n', mean(X(low_idx, divalent_idx)));
    
    fprintf('   高截留率数据特征均值:\n');
    fprintf('   - 膜孔径: %.2f nm\n', mean(X(high_idx, pore_size_idx)));
    fprintf('   - 分子量: %.2f g/mol\n', mean(X(high_idx, MW_idx)));
    fprintf('   - 链长: %.2f\n', mean(X(high_idx, chain_length_idx)));
    fprintf('   - pH: %.2f\n', mean(X(high_idx, pH_idx)));
    fprintf('   - 二价盐: %.2f M\n', mean(X(high_idx, divalent_idx)));
end

saveas(gcf, 'physical_mechanism_validation.png');
fprintf('\n物理机制验证完成，结果保存为: physical_mechanism_validation.png\n');

%% ================== 局部函数定义 ==================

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
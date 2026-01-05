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

% ✅ 修正后的 Adaboost 预测（反归一化）
% 先把 K 个弱学习器在 Xn 上的输出堆成 K×N，再做 weight(1×K) * Y(K×N) = 1×N
predictADA = @(Xn) local_predictADA(Xn, models, weight, Pn_train, ts);
predADA    = @(Xn) predictADA(Xn);   % 供 perm_importance 调用

%% ================== PFI：<80 vs ≥80 分段重要性 ==================
if N > 0
    thr = 80;                               % 分段阈值
    idx_low  = T_test <  thr;
    idx_high = T_test >= thr;

    Pn_low  = Pn_test(:, idx_low);
    Pn_high = Pn_test(:, idx_high);
    y_low   = T_test(:, idx_low);
    y_high  = T_test(:, idx_high);

    % 选择要分析哪个模型的特征重要性：predADA 或 predKELM
    pred = predADA;                         % ← 如要看 KELM，把这一行改为 predKELM

    nRepeats = 10;                          % 置换重复次数（可调）
    imp_low  = perm_importance(pred, Pn_low,  y_low,  nRepeats);
    imp_high = perm_importance(pred, Pn_high, y_high, nRepeats);

    % 归一化为百分比（防除零）
    if sum(imp_low)  > 0, imp_low  = 100 * imp_low  / sum(imp_low);  end
    if sum(imp_high) > 0, imp_high = 100 * imp_high / sum(imp_high); end

    % Top-K 特征（按两段的最大贡献排序）
    [~, order] = sort(max([imp_low; imp_high], [], 1), 'descend');
    topK = min(15, numel(order));
    ord = order(1:topK);

    % 若 featNames 不足/不匹配，兜底
    if numel(featNames) ~= f_
        featNames = arrayfun(@(i) sprintf('x%d', i), 1:f_, 'UniformOutput', false);
    end

    % —— 导出表 —— 
    T_imp = table(featNames(ord)', imp_low(ord)', imp_high(ord)', ...
        'VariableNames', {'Feature', sprintf('LT_%g',thr), sprintf('GE_%g',thr)});
    writetable(T_imp, 'feature_importance_table.csv');

    % —— 绘图（单图、分组柱状图） —— 
    figure('Color','w','Position',[160 160 1200 600]);
    barData = [imp_low(ord); imp_high(ord)]';
    bar(barData, 'grouped'); % 使用默认颜色
    xticklabels(featNames(ord)); xtickangle(45);
    ylabel('Relative importance (%)', 'FontName','Times New Roman', 'FontSize',18, 'FontWeight','bold');
    legend({sprintf('< %g', thr), sprintf('\\geq %g', thr)}, 'Location','northeast', ...
           'FontName','Times New Roman', 'FontSize',14);
    title(sprintf('Feature importance: True < %g vs True \\geq %g', thr, thr), ...
          'FontName','Times New Roman', 'FontSize',18, 'FontWeight','bold');
    set(gca,'FontSize',14); grid on; box on;
    saveas(gcf, 'feature_importance_plot.png');
end

%% ==================（可选）散点对比图 ==================
if N > 0
    figure('Color','w','Position',[120 120 1200 600]);
    scatter(T_train, T_sim_KELM_train, 60, 'o', 'MarkerFaceColor',[0.6,0.8,0.2], 'MarkerEdgeColor',[0 0 0], 'DisplayName','KELM (Train)'); hold on;
    scatter(T_test,  T_sim_KELM_test,  60, 's', 'MarkerFaceColor',[0.4,0.7,0.4], 'MarkerEdgeColor',[0 0 0], 'DisplayName','KELM (Test)');
    scatter(T_train, T_sim1,            60, '^', 'MarkerFaceColor',[0.2,0.4,0.9], 'MarkerEdgeColor',[0 0 0], 'DisplayName','SSA-KELM-Adaboost (Train)');
    scatter(T_test,  T_sim2,            60, 'd', 'MarkerFaceColor',[0.1,0.3,0.7], 'MarkerEdgeColor',[0 0 0], 'DisplayName','SSA-KELM-Adaboost (Test)');
    mn = min([T_train, T_test], [], 'all'); mx = max([T_train, T_test], [], 'all');
    plot([mn,mx], [mn,mx], '--k', 'LineWidth',1.5, 'DisplayName','Ideal Prediction');
    xlabel('True Value',  'fontsize',20, 'FontName','Times New Roman', 'FontWeight','bold');
    ylabel('Predicted Value','fontsize',20, 'FontName','Times New Roman', 'FontWeight','bold');
    title('Comparison of KELM and SSA-KELM-Adaboost', 'fontsize',22, 'FontName','Times New Roman', 'FontWeight','bold');
    legend('Location','NorthWest', 'FontName','Times New Roman','FontSize',12);
    set(gca,'FontSize',12); grid on; box on;
end


%% ================== 局部函数：Adaboost 预测（返回 1×N） ==================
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

%% ================== 局部函数：置换特征重要性 ==================
function imp = perm_importance(predFcn, Xn, y_true, nRepeats)
    % 若分段后为空，返回全零
    if isempty(Xn) || isempty(y_true)
        imp = zeros(1, size(Xn,1));
        return;
    end

    % 强制列向量
    y_true = y_true(:);

    % 基线预测
    yhat = predFcn(Xn);
    yhat = yhat(:);

    % —— 尺寸自检与兜底修正 —— 
    n_true = numel(y_true);
    n_hat  = numel(yhat);
    if n_true ~= n_hat
        % 安全兜底：截断到相同长度，并给出提示
        m = min(n_true, n_hat);
        warning('PFI: 基线 y_true(%d) 与 yhat(%d) 长度不一致，已按 min=%d 截断。', n_true, n_hat, m);
        y_true = y_true(1:m);
        yhat  = yhat(1:m);
    end

    base = sqrt(mean((y_true - yhat).^2));

    d = size(Xn,1);                 % 特征数
    imp = zeros(1,d);

    for j = 1:d
        inc = 0;
        for r = 1:nRepeats
            Xp = Xn;
            if size(Xp,2) == 0
                continue;           % 无样本
            end
            idx = randperm(size(Xp,2));
            Xp(j,:) = Xp(j, idx);   % 仅打乱第 j 个特征

            yhat_p = predFcn(Xp);
            yhat_p = yhat_p(:);

            % —— 置换后同样做尺寸对齐 —— 
            n_hatp = numel(yhat_p);
            n_true = numel(y_true);
            if n_true ~= n_hatp
                m = min(n_true, n_hatp);
                warning('PFI: 置换后 y_true(%d) 与 yhat_p(%d) 长度不一致，已按 min=%d 截断。', n_true, n_hatp, m);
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

    % 数值稳定：负值截断为0
    imp = max(imp, 0);
end



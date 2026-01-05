%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('train-A.xlsx');

%%  数据分析
num_size = 0.8;                              % 训练集占数据集比例
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
res = res(randperm(num_samples), :);         % 打乱数据集（不希望打乱时，注释该行）
num_train_s = round(num_size * num_samples); % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%%  划分训练集和测试集
P_train = res(1: num_train_s, 1: f_)';
T_train = res(1: num_train_s, f_ + 1: end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1: end, 1: f_)';
T_test = res(num_train_s + 1: end, f_ + 1: end)';
N = size(P_test, 2);

%% 数据归一化
[Pn_train ,ps]= mapminmax(P_train, 0, 1);
[Tn_train, ts]= mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% KELM 预测
[~, OutputWeight_KELM] = kelmTrain(Pn_train, Tn_train, 1, 'rbf', 1);
T_sim_KELM_train = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_train);
T_sim_KELM_test = kelmPredict(Pn_train, OutputWeight_KELM, 'rbf', 1, Pn_test);
T_sim_KELM_train = mapminmax('reverse', T_sim_KELM_train, ts);
T_sim_KELM_test = mapminmax('reverse', T_sim_KELM_test, ts);

%% SSA-KELM-Adaboost 训练
pop=50; Max_iteration=20; dim=2; lb=[0.0001,0.01]; ub=[100,200];
fobj = @(x) fun(x,Pn_train,Tn_train,Pn_test,T_test,ts);
[Best_pos,~,~]=SSA(pop,Max_iteration,lb,ub,dim,fobj);
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';

K = 400;                       % 弱回归器个数
D = ones(1, M) / M;
for i = 1 : K
    [~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    InputWeight = OutputWeight;
    t_sim1(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_train);
    t_sim2(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_test);
    Error(i, :) = t_sim1(i, :) - Tn_train;
    weight(i) = 0;
    for j = 1 : M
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
for i = 1 : K
    output1 = (weight(i) * t_sim1(i, :));
    output2 = (weight(i) * t_sim2(i, :));
    T_sim1 = output1 + T_sim1;
    T_sim2 = output2 + T_sim2;
end
T_sim1 = mapminmax('reverse', T_sim1, ts);
T_sim2 = mapminmax('reverse', T_sim2, ts);

%% 计算误差和统计指标
error_KELM = abs(T_test - T_sim_KELM_test); % KELM 的绝对误差
error_Adaboost = abs(T_test - T_sim2);      % SSA-KELM-Adaboost 的绝对误差

% KELM 指标
R2_KELM = 1 - sum((T_test - T_sim_KELM_test).^2) / sum((T_test - mean(T_test)).^2);
RMSE_KELM = sqrt(mean((T_test - T_sim_KELM_test).^2));
MAE_KELM = mean(abs(T_test - T_sim_KELM_test));

% SSA-KELM-Adaboost 指标
R2_Adaboost = 1 - sum((T_test - T_sim2).^2) / sum((T_test - mean(T_test)).^2);
RMSE_Adaboost = sqrt(mean((T_test - T_sim2).^2));
MAE_Adaboost = mean(abs(T_test - T_sim2));

% 显示指标
disp(['KELM R²: ', num2str(R2_KELM), ', RMSE: ', num2str(RMSE_KELM), ', MAE: ', num2str(MAE_KELM)]);
disp(['SSA-KELM-Adaboost R²: ', num2str(R2_Adaboost), ', RMSE: ', num2str(RMSE_Adaboost), ', MAE: ', num2str(MAE_Adaboost)]);

%% 绘图 - KELM 和 SSA-KELM-Adaboost 预测结果
% figure;
% scatter(T_train, T_sim_KELM_train, 'o', 'MarkerFaceColor', [0.6, 0.8, 0.2], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'KELM (Train)');
% hold on;
% scatter(T_test, T_sim_KELM_test, 's', 'MarkerFaceColor', [0.4, 0.7, 0.4], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'KELM (Test)');
% scatter(T_train, T_sim1, '^', 'MarkerFaceColor', [0.2, 0.4, 0.9], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'SSA-KELM-Adaboost (Train)');
% scatter(T_test, T_sim2, 'd', 'MarkerFaceColor', [0.1, 0.3, 0.7], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'SSA-KELM-Adaboost (Test)');
% plot([min(T_train), max(T_test)], [min(T_train), max(T_test)], '--k', 'LineWidth', 1.5, 'DisplayName', 'Ideal Prediction');
% xlabel('True Value', 'fontsize', 70, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% ylabel('Predicted Value', 'fontsize', 70, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% title('Comparison of KELM and SSA-KELM-Adaboost', 'fontsize', 80, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% legend('Location', 'NorthWest', 'FontName', 'Times New Roman','FontSize', 25, 'FontName', 'Times New Roman');
% % 修改刻度线下方的数字字体
% set(gca, 'FontSize', 20);  % 增加字体大小并加粗
% grid on;
% hold off;
figure;

% 绘制训练集数据点
scatter(T_train, T_sim_KELM_train, 100, 'o', 'MarkerFaceColor', [0.6, 0.8, 0.2], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'KELM (Train)');
hold on;
% 绘制测试集数据点
scatter(T_test, T_sim_KELM_test, 100, 's', 'MarkerFaceColor', [0.4, 0.7, 0.4], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'KELM (Test)');
% 绘制训练集SSA-KELM-Adaboost数据点
scatter(T_train, T_sim1, 100, '^', 'MarkerFaceColor', [0.2, 0.4, 0.9], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'SSA-KELM-Adaboost (Train)');
% 绘制测试集SSA-KELM-Adaboost数据点
scatter(T_test, T_sim2, 100, 'd', 'MarkerFaceColor', [0.1, 0.3, 0.7], 'MarkerEdgeColor', [0 0 0], 'DisplayName', 'SSA-KELM-Adaboost (Test)');
% 绘制理想预测线
plot([min(T_train), max(T_test)], [min(T_train), max(T_test)], '--k', 'LineWidth', 1.5, 'DisplayName', 'Ideal Prediction');

% 设置坐标轴标签
xlabel('True Value', 'fontsize', 70, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
ylabel('Predicted Value', 'fontsize', 70, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

% 设置标题
title('Comparison of KELM and SSA-KELM-Adaboost', 'fontsize', 80, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

% 设置图例
legend('Location', 'NorthWest', 'FontName', 'Times New Roman', 'FontSize', 20, 'FontWeight', 'bold');

% 修改坐标轴刻度字体大小和加粗
set(gca, 'FontSize', 40);  % 设置坐标轴刻度数字的字体大小和加粗

% 开启网格
grid on;
hold off;


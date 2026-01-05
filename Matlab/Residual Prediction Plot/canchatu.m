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
[Pn_train, ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% ==================== 1. 基础KELM模型 ====================
disp('=== 训练基础KELM模型 ===');
Regularization_coefficient_KELM = 1;  % 固定正则化系数
Kernel_para_KELM = 1;                 % 固定核参数
Kernel_type = 'rbf';

% 训练KELM模型
[~, OutputWeight_KELM] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient_KELM, Kernel_type, Kernel_para_KELM);

% 预测
T_sim1_KELM = kelmPredict(Pn_train, OutputWeight_KELM, Kernel_type, Kernel_para_KELM, Pn_train);
T_sim2_KELM = kelmPredict(Pn_train, OutputWeight_KELM, Kernel_type, Kernel_para_KELM, Pn_test);

% 反归一化
T_sim1_KELM = mapminmax('reverse', T_sim1_KELM, ts);
T_sim2_KELM = mapminmax('reverse', T_sim2_KELM, ts);

% 计算性能指标
R1_KELM = 1 - norm(T_train - T_sim1_KELM)^2 / norm(T_train - mean(T_train))^2;
R2_KELM = 1 - norm(T_test - T_sim2_KELM)^2 / norm(T_test - mean(T_test))^2;
RMSE1_KELM = sqrt(mean((T_sim1_KELM - T_train).^2));
RMSE2_KELM = sqrt(mean((T_sim2_KELM - T_test).^2));

disp(['KELM训练集 R2: ', num2str(R1_KELM), ' RMSE: ', num2str(RMSE1_KELM)]);
disp(['KELM测试集 R2: ', num2str(R2_KELM), ' RMSE: ', num2str(RMSE2_KELM)]);

%% ==================== 2. SSA-KELM-AdaBoost模型 ====================
disp('=== 训练SSA-KELM-AdaBoost模型 ===');
% 麻雀优化算法参数设置
pop = 50;                    % 种群数量
Max_iteration = 20;          % 最大迭代次数
dim = 2;                     % 优化参数维度
lb = [0.0001, 0.01];         % 下界
ub = [300, 200];             % 上界

% 定义目标函数
fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);

% 运行SSA优化
[Best_pos_SSA, Best_score_SSA, SSA_curve] = SSA(pop, Max_iteration, lb, ub, dim, fobj);

% 获取最优参数
Regularization_coefficient_SSA = Best_pos_SSA(1);
Kernel_para_SSA = Best_pos_SSA(2);

% AdaBoost参数设置
K = 400;                       % 弱回归器个数

% 权重初始化
D = ones(1, M) / M;

% 预分配存储空间
t_sim1_boost = zeros(K, M);  % 训练集预测
t_sim2_boost = zeros(K, N);  % 测试集预测
weight_boost = zeros(1, K);  % 弱回归器权重
Error_boost = zeros(K, M);   % 误差存储

% AdaBoost训练过程
for i = 1:K
    % 训练单个KELM弱回归器
    [~, OutputWeight_temp] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient_SSA, Kernel_type, Kernel_para_SSA);
    InputWeight_temp = OutputWeight_temp;
    
    % 预测
    t_sim1_boost(i, :) = kelmPredict(Pn_train, InputWeight_temp, Kernel_type, Kernel_para_SSA, Pn_train);
    t_sim2_boost(i, :) = kelmPredict(Pn_train, InputWeight_temp, Kernel_type, Kernel_para_SSA, Pn_test);
    
    % 计算误差
    Error_boost(i, :) = t_sim1_boost(i, :) - Tn_train;
    
    % 调整样本权重
    weight_boost(i) = 0;
    for j = 1:M
        if abs(Error_boost(i, j)) > 0.02
            weight_boost(i) = weight_boost(i) + D(i, j);
            D(i + 1, j) = D(i, j) * 1.1;
        else
            D(i + 1, j) = D(i, j);
        end
    end
    
    % 计算弱回归器权重
    weight_boost(i) = 0.5 / exp(abs(weight_boost(i)));
    
    % 权重归一化
    D(i + 1, :) = D(i + 1, :) / sum(D(i + 1, :));
end

% 强预测器集成
weight_boost = weight_boost / sum(weight_boost);

T_sim1_AdaBoost = zeros(1, M);
T_sim2_AdaBoost = zeros(1, N);

for i = 1:K
    T_sim1_AdaBoost = T_sim1_AdaBoost + weight_boost(i) * t_sim1_boost(i, :);
    T_sim2_AdaBoost = T_sim2_AdaBoost + weight_boost(i) * t_sim2_boost(i, :);
end

% 反归一化
T_sim1_AdaBoost = mapminmax('reverse', T_sim1_AdaBoost, ts);
T_sim2_AdaBoost = mapminmax('reverse', T_sim2_AdaBoost, ts);

% 计算性能指标
R1_AdaBoost = 1 - norm(T_train - T_sim1_AdaBoost)^2 / norm(T_train - mean(T_train))^2;
R2_AdaBoost = 1 - norm(T_test - T_sim2_AdaBoost)^2 / norm(T_test - mean(T_test))^2;
RMSE1_AdaBoost = sqrt(mean((T_sim1_AdaBoost - T_train).^2));
RMSE2_AdaBoost = sqrt(mean((T_sim2_AdaBoost - T_test).^2));

disp(['SSA-KELM-AdaBoost训练集 R2: ', num2str(R1_AdaBoost), ' RMSE: ', num2str(RMSE1_AdaBoost)]);
disp(['SSA-KELM-AdaBoost测试集 R2: ', num2str(R2_AdaBoost), ' RMSE: ', num2str(RMSE2_AdaBoost)]);

%% ==================== 性能指标计算 ====================
% MAE
mae1_KELM = mean(abs(T_sim1_KELM - T_train));
mae2_KELM = mean(abs(T_sim2_KELM - T_test));
mae1_AdaBoost = mean(abs(T_sim1_AdaBoost - T_train));
mae2_AdaBoost = mean(abs(T_sim2_AdaBoost - T_test));

% MAPE
maep1_KELM = mean(abs((T_sim1_KELM - T_train)./T_train));
maep2_KELM = mean(abs((T_sim2_KELM - T_test)./T_test));
maep1_AdaBoost = mean(abs((T_sim1_AdaBoost - T_train)./T_train));
maep2_AdaBoost = mean(abs((T_sim2_AdaBoost - T_test)./T_test));

% 显示所有指标
disp('=== 详细性能指标 ===');
fprintf('%-20s %-8s %-8s %-8s %-8s %-8s\n', 'Model', 'Train_R2', 'Test_R2', 'Train_RMSE', 'Test_RMSE', 'Test_MAE');
fprintf('%-20s %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f\n', 'KELM', R1_KELM, R2_KELM, RMSE1_KELM, RMSE2_KELM, mae2_KELM);
fprintf('%-20s %-8.4f %-8.4f %-8.4f %-8.4f %-8.4f\n', 'SSA-KELM-AdaBoost', R1_AdaBoost, R2_AdaBoost, RMSE1_AdaBoost, RMSE2_AdaBoost, mae2_AdaBoost);

%% ==================== 绘制对比图 ====================
%% 1. SSA收敛曲线
figure('Position', [100, 100, 800, 600])
plot(SSA_curve, 'b-', 'LineWidth', 2);
grid on;
xlabel('Iteration Times', 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('Fitness Value', 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold');
title('SSA Convergence Curve', 'FontName', 'Times New Roman', 'FontSize', 18, 'FontWeight', 'bold');

%% 2. 模型拟合图和残差图对比
% KELM拟合图和残差图
figure('Position', [100, 100, 1200, 500])
subplot(1,2,1)
plot(T_test, T_sim2_KELM, 'o', 'Markersize', 7, 'Color', [0 0.447 0.741]);
xlabel('True value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
ylabel('Predicted value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
title('KELM','FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
hold on;
x_range = [min(T_test), max(T_test)];
plot(x_range, x_range, 'k-', 'LineWidth', 2, 'DisplayName', 'Parity line');
h = lsline;
set(h, 'LineWidth', 2, 'LineStyle', '--', 'Color', [0.85 0.33 0.1])
legend('Data', 'Parity line', 'Fit Line', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 20);
grid on;

subplot(1,2,2)
residuals_KELM = T_sim2_KELM - T_test;
plot(T_test, residuals_KELM, 'ro', 'Markersize', 7);
xlabel('True value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
ylabel('Residuals (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
title({'KELM', 'Test Set Residuals'}, ...
      'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
hold on;
plot(x_range, [0 0], 'k-', 'LineWidth', 2);
legend('Residuals', 'Zero line', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 20);
grid on;

% SSA-KELM-AdaBoost拟合图和残差图
figure('Position', [100, 100, 1200, 500])
subplot(1,2,1)
plot(T_test, T_sim2_AdaBoost, 'o', 'Markersize', 7, 'Color', [0.494 0.184 0.556]);
xlabel('True value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
ylabel('Predicted value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
title('SSA-KELM-AdaBoost','FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
hold on;
plot(x_range, x_range, 'k-', 'LineWidth', 2, 'DisplayName', 'Parity line');
h = lsline;
set(h, 'LineWidth', 2, 'LineStyle', '--', 'Color', [0.85 0.33 0.1])
legend('Data', 'Parity line', 'Fit Line', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 20);
grid on;

subplot(1,2,2)
residuals_AdaBoost = T_sim2_AdaBoost - T_test;
plot(T_test, residuals_AdaBoost, 'bo', 'Markersize', 7);
xlabel('True value (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
ylabel('Residuals (%)', 'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
title({'SSA-KELM-AdaBoost', 'Test Set Residuals'}, ...
      'FontName', 'Times New Roman', 'FontSize', 24, 'FontWeight', 'bold')
hold on;
plot(x_range, [0 0], 'k-', 'LineWidth', 2);
legend('Residuals', 'Zero line', 'Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 20);
grid on;

%% 3. 测试集相对误差对比图
figure('Position', [100, 100, 1200, 600])

% 计算相对误差（百分比）
relative_error_KELM = (T_sim2_KELM - T_test) ./ T_test * 100;
relative_error_AdaBoost = (T_sim2_AdaBoost - T_test) ./ T_test * 100;

% 创建分组柱状图
x = 1:N;
bar_width = 0.35;

% 绘制KELM误差（蓝色）
bar(x - bar_width/2, relative_error_KELM, bar_width, 'FaceColor', [0 0.447 0.741], 'EdgeColor', 'none');
hold on;

% 绘制SSA-KELM-AdaBoost误差（红色）
bar(x + bar_width/2, relative_error_AdaBoost, bar_width, 'FaceColor', [0.85 0.33 0.1], 'EdgeColor', 'none');

xlabel('Sample', 'FontSize', 16, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
ylabel('Relative Error (%)', 'FontSize', 16, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
title('Comparison of Test Set Relative Errors: KELM vs SSA-KELM-AdaBoost', ...
      'FontSize', 18, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
legend('KELM', 'SSA-KELM-AdaBoost', 'Location', 'northeast', ...
       'FontSize', 14, 'FontName', 'Times New Roman');
grid on;
xlim([0.5, N + 0.5]);

% 添加零误差参考线
plot(xlim, [0 0], 'k-', 'LineWidth', 1.5, 'HandleVisibility', 'off');

%% 4. 预测值与真实值对比图
figure('Position', [100, 100, 1200, 500])
subplot(1,2,1)
plot(1:N, T_test, 'k-o', 'LineWidth', 2, 'MarkerSize', 4, 'MarkerFaceColor', 'k');
hold on;
plot(1:N, T_sim2_KELM, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'MarkerFaceColor', 'b');
plot(1:N, T_sim2_AdaBoost, 'r-^', 'LineWidth', 1.5, 'MarkerSize', 4, 'MarkerFaceColor', 'r');
xlabel('Sample', 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
ylabel('Rejection Rate (%)', 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
title('Prediction Comparison', 'FontSize', 16, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
legend('True Value', 'KELM', 'SSA-KELM-AdaBoost', 'Location', 'best', 'FontSize', 12, 'FontName', 'Times New Roman');
grid on;

subplot(1,2,2)
error_KELM = abs(T_sim2_KELM - T_test);
error_AdaBoost = abs(T_sim2_AdaBoost - T_test);
plot(1:N, error_KELM, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
hold on;
plot(1:N, error_AdaBoost, 'r-s', 'LineWidth', 1.5, 'MarkerSize', 4);
xlabel('Sample', 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
ylabel('Absolute Error (%)', 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
title('Absolute Error Comparison', 'FontSize', 16, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
legend('KELM', 'SSA-KELM-AdaBoost', 'Location', 'best', 'FontSize', 12, 'FontName', 'Times New Roman');
grid on;

%% 5. 性能提升分析
improvement_R2 = (R2_AdaBoost - R2_KELM) / R2_KELM * 100;
improvement_RMSE = (RMSE2_KELM - RMSE2_AdaBoost) / RMSE2_KELM * 100;

disp('=== 性能提升分析 ===');
fprintf('测试集R²提升: %.2f%% (从 %.4f 到 %.4f)\n', improvement_R2, R2_KELM, R2_AdaBoost);
fprintf('测试集RMSE降低: %.2f%% (从 %.4f 到 %.4f)\n', improvement_RMSE, RMSE2_KELM, RMSE2_AdaBoost);
fprintf('测试集MAE降低: %.2f%% (从 %.4f 到 %.4f)\n', ...
        (mae2_KELM - mae2_AdaBoost)/mae2_KELM*100, mae2_KELM, mae2_AdaBoost);

% 性能对比柱状图
figure('Position', [100, 100, 800, 600])
metrics = [R2_KELM, R2_AdaBoost; RMSE2_KELM, RMSE2_AdaBoost; mae2_KELM, mae2_AdaBoost];
bar(metrics, 'FaceColor', 'flat');
set(gca, 'XTickLabel', {'R²', 'RMSE', 'MAE'});
ylabel('Value', 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
title('Performance Comparison on Test Set', 'FontSize', 16, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
legend('KELM', 'SSA-KELM-AdaBoost', 'Location', 'best', 'FontSize', 12, 'FontName', 'Times New Roman');
grid on;

% 在柱状图上添加数值标签
for i = 1:size(metrics, 1)
    for j = 1:size(metrics, 2)
        text(i + (j-1.5)*0.2, metrics(i,j) + 0.01*max(metrics(:)), ...
             num2str(metrics(i,j), '%.3f'), ...
             'HorizontalAlignment', 'center', 'FontSize', 10, 'FontName', 'Times New Roman');
    end
end
%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('中链学习率.xlsx');

%%  数据分析
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%%  手动划分训练集和测试集
temp = randperm(480);

P_train = res(temp(1: 317), 1: 12)';
T_train = res(temp(1: 317), 13)';
M = size(P_train, 2);

P_test = res(temp(318: end), 1: 12)';
T_test = res(temp(318: end), 13)';
N = size(P_test, 2);

%% 归一化
[Pn_train, ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
% 测试集的归一化
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% 麻雀参数设置
pop = 50;               % 种群数量
Max_iteration = 20;     % 设定最大迭代次数
dim = 2;                % 维度为2，即优化两个参数，正则化系数 C 和核函数参数 S
lb = [0.0001, 0.01];    % 下边界
ub = [300, 200];        % 上边界
fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);
[Best_pos, Best_score, SSA_curve] = SSA(pop, Max_iteration, lb, ub, dim, fobj); % 开始优化

%% 将适应度值转换为R²值（适应度 = 1 - R²，所以 R² = 1 - 适应度）
R2_curve = 1 - SSA_curve;

%% 绘制SSA收敛曲线（显示R²值）
figure('Position', [100, 100, 800, 600]);  % 适中尺寸
plot(R2_curve, 'linewidth', 4, 'Color', [0, 0.447, 0.741], 'Marker', 'o', 'MarkerSize', 4, 'MarkerFaceColor', [0, 0.447, 0.741]);
grid on;
xlabel('Iteration', 'FontName', 'Times New Roman', 'FontSize', 26, 'FontWeight', 'bold');
ylabel('R²', 'FontName', 'Times New Roman', 'FontSize', 26, 'FontWeight', 'bold');
title('Middle-chain Learning Curve', 'FontName', 'Times New Roman', 'FontSize', 30, 'FontWeight', 'bold');
set(gca, 'GridAlpha', 0.2, 'LineWidth', 2, 'FontSize', 22, 'Box', 'on');

% 设置坐标轴范围，让曲线更突出
xlim([1, Max_iteration]);
ylim([min(R2_curve)*0.95, max(R2_curve)*1.05]);

% 添加图例显示最终R²值
final_R2 = R2_curve(end);
legend(sprintf('Final R² = %.2f', final_R2), ...
       'FontSize', 26, 'FontWeight', 'bold', 'FontName', 'Times New Roman', ...
       'Location', 'southeast', 'Box', 'on', 'EdgeColor', [0.5, 0.5, 0.5]);
% 添加网格美化
set(gca, 'GridColor', [0.8, 0.8, 0.8], 'GridAlpha', 0.3);
%% 获取最优正则化系数 C 和核函数参数 S
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';

%% 创建/训练
K = 400;                % 弱回归器个数

%% 权重初始化
D = ones(1, M) / M;

%% 弱回归器回归
for i = 1 : K
    %% 训练模型
    [~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    InputWeight = OutputWeight;
    
    %% 仿真预测
    t_sim1(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_train);
    t_sim2(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_test);

    %% 预测误差
    Error(i, :) = t_sim1(i, :) - Tn_train;

    %% 调整D值
    weight(i) = 0;
    for j = 1 : M
        if abs(Error(i, j)) > 0.02
            weight(i) = weight(i) + D(i, j);
            D(i + 1, j) = D(i, j) * 1.1;
        else
            D(i + 1, j) = D(i, j);
        end
    end
    
    %% 弱回归器i权重
    weight(i) = 0.5 / exp(abs(weight(i)));
    
    %% D值归一化
    D(i + 1, :) = D(i + 1, :) / sum(D(i + 1, :));
end

%% 强预测器预测
weight = weight / sum(weight);

%% 强回归器输出结果
T_sim1 = zeros(1, M);
T_sim2 = zeros(1, N);

for i = 1 : K
    output1 = (weight(i) * t_sim1(i, :));
    output2 = (weight(i) * t_sim2(i, :));
    
    T_sim1 = output1 + T_sim1;
    T_sim2 = output2 + T_sim2;
end

%% 数据反归一化
T_sim1 = mapminmax('reverse', T_sim1, ts);
T_sim2 = mapminmax('reverse', T_sim2, ts);

%% 相关指标计算
% R2
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test - T_sim2)^2 / norm(T_test - mean(T_test))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

% MAE
mae1 = sum(abs(T_sim1 - T_train)) ./ M;
mae2 = sum(abs(T_sim2 - T_test)) ./ N;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

% MAPE
maep1 = sum(abs(T_sim1 - T_train)./T_train) ./ M;
maep2 = sum(abs(T_sim2 - T_test)./T_test) ./ N;

disp(['训练集数据的MAPE为：', num2str(maep1)])
disp(['测试集数据的MAPE为：', num2str(maep2)])

% RMSE
RMSE1 = sqrt(sumsqr(T_sim1 - T_train)/M);
RMSE2 = sqrt(sumsqr(T_sim2 - T_test)/N);

disp(['训练集数据的RMSE为：', num2str(RMSE1)])
disp(['测试集数据的RMSE为：', num2str(RMSE2)])

% MSE
MSE1 = mean((T_sim1 - T_train).^2);
MSE2 = mean((T_sim2 - T_test).^2);

disp(['训练集数据的MSE为：', num2str(MSE1)]);
disp(['测试集数据的MSE为：', num2str(MSE2)]);

% 显示最终模型性能
fprintf('\n=== 最终模型性能 ===\n');
fprintf('训练集 R²: %.4f\n', R1);
fprintf('测试集 R²: %.4f\n', R2);
fprintf('测试集 RMSE: %.4f\n', RMSE2);
fprintf('最优参数: C = %.4f, gamma = %.4f\n', Regularization_coefficient, Kernel_para);

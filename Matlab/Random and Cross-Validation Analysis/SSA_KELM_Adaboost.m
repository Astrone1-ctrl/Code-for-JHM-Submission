%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('Membrane.xlsx');

%%  数据分析
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%%  划分训练集和测试集
temp = randperm(480);

P_train = res(temp(1: 375), 1: 12)';
T_train = res(temp(1: 375), 13)';
M = size(P_train, 2);

P_test = res(temp(376: end), 1: 12)';
T_test = res(temp(376: end), 13)';
N = size(P_test, 2);

%% 归一化
[Pn_train, ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% 麻雀参数设置
pop = 50; % 种群数量
Max_iteration = 20; % 设定最大迭代次数
dim = 2; % 维度为2，即优化两个参数
lb = [0.0001, 0.01]; % 下边界
ub = [300, 200]; % 上边界
fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);
[Best_pos, Best_score, SSA_curve] = SSA(pop, Max_iteration, lb, ub, dim, fobj);

figure
plot(SSA_curve, 'linewidth', 1.5);
grid on;
xlabel('Iteration Times', 'FontName', 'Times New Roman', 'FontSize', 25);
ylabel('Fitness Value', 'FontName', 'Times New Roman', 'FontSize', 25);
title('SSA Convergence Curve', 'FontName', 'Times New Roman', 'FontSize', 25);

%% 获取最优正则化系数 C 和核函数参数 S
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';

%% AdaBoost集成
K = 400; % 弱回归器个数
D = ones(1, M) / M; % 权重初始化

% 弱回归器回归
for i = 1:K
    % 训练模型
    [~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    InputWeight = OutputWeight;
    
    % 仿真预测
    t_sim1(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_train);
    t_sim2(i, :) = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_test);
    
    % 预测误差
    Error(i, :) = t_sim1(i, :) - Tn_train;
    
    % 调整D值
    weight(i) = 0;
    for j = 1:M
        if abs(Error(i, j)) > 0.02
            weight(i) = weight(i) + D(i, j);
            D(i + 1, j) = D(i, j) * 1.1;
        else
            D(i + 1, j) = D(i, j);
        end
    end
    
    % 弱回归器i权重
    weight(i) = 0.5 / exp(abs(weight(i)));
    
    % D值归一化
    D(i + 1, :) = D(i + 1, :) / sum(D(i + 1, :));
end

% 强预测器预测
weight = weight / sum(weight);

% 强回归器输出结果
T_sim1 = zeros(1, M);
T_sim2 = zeros(1, N);

for i = 1:K
    output1 = (weight(i) * t_sim1(i, :));
    output2 = (weight(i) * t_sim2(i, :));
    T_sim1 = output1 + T_sim1;
    T_sim2 = output2 + T_sim2;
end

% 数据反归一化
T_sim1 = mapminmax('reverse', T_sim1, ts);
T_sim2 = mapminmax('reverse', T_sim2, ts);

%%  性能评估
error1 = sqrt(sum((T_sim1 - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2 - T_test).^2) ./ N);

%  R2
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test - T_sim2)^2 / norm(T_test - mean(T_test))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

%  MAE
mae1 = sum(abs(T_sim1 - T_train)) ./ M;
mae2 = sum(abs(T_sim2 - T_test)) ./ N;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

%  RMSE
RMSE1 = sqrt(sumsqr(T_sim1 - T_train) / M);
RMSE2 = sqrt(sumsqr(T_sim2 - T_test) / N);

disp(['训练集数据的RMSE为：', num2str(RMSE1)])
disp(['测试集数据的RMSE为：', num2str(RMSE2)])

%  MSE
MSE1 = mean((T_sim1 - T_train).^2);
MSE2 = mean((T_sim2 - T_test).^2);

disp(['训练集数据的MSE为：', num2str(MSE1)]);
disp(['测试集数据的MSE为：', num2str(MSE2)]);

%% 绘图
figure
plot(T_test, T_sim2, 'o', 'Markersize', 7);
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
string1 = {'Test set'; ['R^2=' num2str(R2, '%.2f') '  RMSE=' num2str(error2, '%.2f')]};
title(string1, 'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on; h = lsline();
set(h, 'LineWidth', 2, 'LineStyle', '-', 'Color', [1 0 0])
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');


% %%  绘图（保持原有绘图代码）
% figure
% plot(T_sim1, '-s', 'Color', [255 0 0]./255, 'linewidth', 1, 'Markersize', 5, 'MarkerFaceColor', [250 0 0]./255)
% hold on 
% plot(T_train, '-o', 'Color', [150 150 150]./255, 'linewidth', 0.8, 'Markersize', 4, 'MarkerFaceColor', [150 150 150]./255)
% legend('SSA-KELM-Adaboost fits the training data', 'Actual analysis data', 'Location', 'NorthWest', 'FontName', 'Times New Roman');
% title('SSA-KELM-Adaboost predicted results and true values', 'fontsize', 12, 'FontName', 'Times New Roman')
% xlabel('Sample', 'fontsize', 12, 'FontName', 'Times New Roman');
% ylabel('Data', 'fontsize', 12, 'FontName', 'Times New Roman');
% xlim([1 M])
% 
% figure
% plot(T_sim2, '-s', 'Color', [0 0 255]./255, 'linewidth', 1, 'Markersize', 5, 'MarkerFaceColor', [0 0 255]./255)
% hold on 
% plot(T_test, '-o', 'Color', [0 0 0]./255, 'linewidth', 0.8, 'Markersize', 4, 'MarkerFaceColor', [0 0 0]./255)
% legend('SSA-KELM-Adaboost predictive test set data', 'Actual analysis data', 'Location', 'NorthWest', 'FontName', 'Times New Roman');
% title('SSA-KELM-Adaboost predicted results and true values', 'fontsize', 12, 'FontName', 'Times New Roman')
% xlabel('Sample', 'fontsize', 12, 'FontName', 'Times New Roman');
% ylabel('Data', 'fontsize', 12, 'FontName', 'Times New Roman');
% xlim([1 N])
% 
% %% 绘制线性拟合图
% figure
% plot(T_train, T_sim1, 'o', 'Markersize', 7);
% xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% string = {'Training set'; ['R^2=' num2str(R1) '  RMSE=' num2str(error1)]};
% title(string, 'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% hold on; h = lsline;
% set(h, 'LineWidth', 2, 'LineStyle', '-', 'Color', [1 0 0])
% legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
% 
% figure
% plot(T_test, T_sim2, 'o', 'Markersize', 7);
% xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% string1 = {'Test set'; ['R^2=' num2str(R2) '  RMSE=' num2str(error2)]};
% title(string1, 'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% hold on; h = lsline();
% set(h, 'LineWidth', 2, 'LineStyle', '-', 'Color', [1 0 0])
% legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');


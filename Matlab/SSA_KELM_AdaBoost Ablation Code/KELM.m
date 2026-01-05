%% 基础KELM模型 - 消融实验版本
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%% 导入数据
res = xlsread('data.xlsx');

%% 数据分析
num_size = 0.8;                              % 训练集占数据集比例
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
res = res(randperm(num_samples), :);         % 打乱数据集
num_train_s = round(num_size * num_samples); % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%% 划分训练集和测试集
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

%% 设置KELM参数（固定参数，不使用优化）
Regularization_coefficient = 1;  % 固定正则化系数
Kernel_para = 1;                 % 固定核参数
Kernel_type = 'rbf';

%% 训练KELM模型
[~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);

%% 预测
T_sim1 = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_train);
T_sim2 = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_test);

%% 反归一化
T_sim1 = mapminmax('reverse', T_sim1, ts);
T_sim2 = mapminmax('reverse', T_sim2, ts);

%% 计算性能指标
% R2
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test - T_sim2)^2 / norm(T_test - mean(T_test))^2;

% RMSE
RMSE1 = sqrt(mean((T_sim1 - T_train).^2));
RMSE2 = sqrt(mean((T_sim2 - T_test).^2));

% MAE
MAE1 = mean(abs(T_sim1 - T_train));
MAE2 = mean(abs(T_sim2 - T_test));

% MAPE
MAPE1 = mean(abs((T_sim1 - T_train)./T_train));
MAPE2 = mean(abs((T_sim2 - T_test)./T_test));

%% 显示结果
disp('=== 基础KELM模型结果 ===')
disp(['训练集 R2: ', num2str(R1), ' RMSE: ', num2str(RMSE1)])
disp(['测试集 R2: ', num2str(R2), ' RMSE: ', num2str(RMSE2)])
disp(['训练集 MAE: ', num2str(MAE1), ' MAPE: ', num2str(MAPE1)])
disp(['测试集 MAE: ', num2str(MAE2), ' MAPE: ', num2str(MAPE2)])


%% 训练集拟合效果图
%% Draw linear fitting plots - KELM Model
%% Training set fitting effect diagram
figure
plot(T_train, T_sim1, 'o', 'Markersize', 7);
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'KELM', ...
       ['Training: R^2 = ', num2str(R1, '%.2f'), ', RMSE = ', num2str(RMSE1, '%.2f')]}, ...
      'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
% title(string, 'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on ;h=lsline;
set(h,'LineWidth',2,'LineStyle','-','Color',[1 0 0])
% Add legend
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');

%% Test set fitting effect diagram
figure
plot(T_test, T_sim2, 'o', 'Markersize', 7);
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
%string1 = {'Test set';['R^2=' num2str(R2)  '  RMSE=' num2str(RMSE2)] };
%title(string1,'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'KELM', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(RMSE2, '%.2f')]}, ...
      'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on ;h=lsline();
set(h,'LineWidth',2,'LineStyle','-','Color',[1 0 0])
% Add legend
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');



%% Training set fitting effect diagram
figure('Position', [100, 100, 500, 600])  % 500×500像素
plot(T_train, T_sim1, 'o', 'Markersize', 7);

% 大幅增加内部留白 - 调整坐标轴在图形内的位置
set(gca, 'Position', [0.20, 0.25, 0.65, 0.65]);  % 大幅增加四周留白
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'KELM', ...
       ['Training: R^2 = ', num2str(R1, '%.2f'), ', RMSE = ', num2str(RMSE1, '%.2f')]}, ...
      'FontSize', 18, 'FontName', 'Times New Roman', 'FontWeight', 'bold')  % 保持18号字体

% 设置坐标轴范围和刻度
xlim([30, 100]);
ylim([30, 100]);
xticks(30:10:100);
yticks(30:10:100);

% 设置图形为正方形
axis square
hold on;
h = lsline;
set(h, 'LineWidth', 2, 'LineStyle', '-', 'Color', [1 0 0])
% 添加Y=T对角线参考线
plot([30, 100], [30, 100], 'k--', 'LineWidth', 2, 'Color', [0 0 0]);
% Add legend
legend('Data', 'Fit Line', 'Y = T', 'Location', 'best', 'FontSize', 16, 'FontName', 'Times New Roman');

%% Test set fitting effect diagram
figure('Position', [100, 100, 500, 600])  % 500×500像素
plot(T_test, T_sim2, 'o', 'Markersize', 7);
% 大幅增加内部留白 - 调整坐标轴在图形内的位置
set(gca, 'Position', [0.20, 0.25, 0.65, 0.65]);  % 大幅增加四周留白

xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'KELM', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(RMSE2, '%.2f')]}, ...
      'FontSize', 18, 'FontName', 'Times New Roman', 'FontWeight', 'bold')  % 保持18号字体

% 设置坐标轴范围和刻度
xlim([30, 100]);
ylim([30, 100]);
xticks(30:10:100);
yticks(30:10:100);

% 设置图形为正方形
axis square

hold on;
h = lsline();
set(h, 'LineWidth', 2, 'LineStyle', '-', 'Color', [1 0 0])
% 添加Y=T对角线参考线
plot([30, 100], [30, 100], 'k--', 'LineWidth', 2, 'Color', [0 0 0]);
% Add legend
legend('Data', 'Fit Line', 'Y = T', 'Location', 'best', 'FontSize', 16, 'FontName', 'Times New Roman');

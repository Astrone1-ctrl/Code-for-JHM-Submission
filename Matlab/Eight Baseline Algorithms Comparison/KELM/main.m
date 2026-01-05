%% 清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%% 导入数据
res = xlsread('train-A.xlsx');

%% 数据分析
num_size = 0.8;                              % 训练集占数据集比例
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
res = res(randperm(num_samples), :);         % 打乱数据集
num_train_s = round(num_size * num_samples); % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%% 划分训练集和测试集
P_train = res(1:num_train_s, 1:f_)';
T_train = res(1:num_train_s, f_ + 1:end)';
P_test = res(num_train_s + 1:end, 1:f_)';
T_test = res(num_train_s + 1:end, f_ + 1:end)';
M = size(P_train, 2);
N = size(P_test, 2);

%% 数据归一化
[Pn_train, ps] = mapminmax(P_train, 0, 1);
[Tn_train, ts] = mapminmax(T_train, 0, 1);
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% 创建/训练KELM模型
Regularization_coefficient = 1; % 根据需要设置
Kernel_type = 'rbf';
Kernel_para = 1; % 根据需要设置

% 训练模型
[~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
T_sim_train = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_train);
T_sim_test = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_test);

%% 反归一化
T_sim_train = mapminmax('reverse', T_sim_train, ts);
T_sim_test = mapminmax('reverse', T_sim_test, ts);

%% 计算误差
%% 相关指标计算
% R2
R1 = 1 - norm(T_train - T_sim_train)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test - T_sim_test)^2 / norm(T_test - mean(T_test))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

% MAE
mae1 = sum(abs(T_sim_train - T_train)) ./ M;
mae2 = sum(abs(T_sim_test - T_test)) ./ N;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

% MAPE
maep1 = sum(abs(T_sim_train - T_train) ./ T_train) ./ M;
maep2 = sum(abs(T_sim_test - T_test) ./ T_test) ./ N;

disp(['训练集数据的MAPE为：', num2str(maep1)])
disp(['测试集数据的MAPE为：', num2str(maep2)])

% RMSE
RMSE1 = sqrt(sumsqr(T_sim_train - T_train) / M);
RMSE2 = sqrt(sumsqr(T_sim_test - T_test) / N);

disp(['训练集数据的RMSE为：', num2str(RMSE1)])
disp(['测试集数据的RMSE为：', num2str(RMSE2)])

%  MSE
MSE1 = mean((T_sim_train - T_train).^2);
MSE2 = mean((T_sim_test - T_test).^2);

disp(['训练集数据的MSE为：', num2str(MSE1)]);
disp(['测试集数据的MSE为：', num2str(MSE2)]);



%% 绘制训练集散点图
%% 绘制散点图
sz = 50;
c = 'k';
figure
scatter(T_test, T_sim_test, sz, c)
hold on
% 绘制拟合线
plot(xlim, ylim, '-', 'Color', [1, 0.75, 0.8], 'LineWidth', 2)
xlabel('True value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
ylabel('Predicted value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
xlim([50 100])
ylim([50 100])

% 使用cell数组创建多行标题 - 修正：使用RMSE2而不是error2
title({'KELM', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(RMSE2, '%.2f')]}, ...
      'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
% 添加框
box on;

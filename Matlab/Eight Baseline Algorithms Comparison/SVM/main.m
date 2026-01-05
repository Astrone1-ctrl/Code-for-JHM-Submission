%% 清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%% 导入数据
res = xlsread('train-A.xlsx');

%% 划分训练集和测试集
temp = randperm(480);

P_train = res(temp(1: 384), 1: 12)'; % 训练集输入
T_train = res(temp(1: 384), 13)';    % 训练集输出
M = size(P_train, 2);                % 训练集样本数

P_test = res(temp(385: end), 1: 12)'; % 测试集输入
T_test = res(temp(385: end), 13)';    % 测试集输出
N = size(P_test, 2);                  % 测试集样本数

%% 数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);          % 归一化训练输入
p_test = mapminmax('apply', P_test, ps_input);           % 按训练归一化参数处理测试输入

[t_train, ps_output] = mapminmax(T_train, 0, 1);         % 归一化训练输出
t_test = mapminmax('apply', T_test, ps_output);          % 按训练归一化参数处理测试输出

%% 转置以适应模型
p_train = p_train'; p_test = p_test';
t_train = t_train'; t_test = t_test';

%% 创建模型
c = 0.3;    % 惩罚因子
g = 0.9;    % 径向基函数参数
cmd = [' -t 2',' -c ',num2str(c),' -g ',num2str(g),' -s 3 -p 0.01'];
model = svmtrain(t_train, p_train, cmd);

%% 仿真预测
[t_sim1, error_1] = svmpredict(t_train, p_train, model); % 训练集预测
[t_sim2, error_2] = svmpredict(t_test , p_test , model); % 测试集预测

%% 数据反归一化
T_sim1 = mapminmax('reverse', t_sim1, ps_output); % 训练集预测反归一化
T_sim2 = mapminmax('reverse', t_sim2, ps_output); % 测试集预测反归一化

%% 均方根误差
% 计算训练集 RMSE
error1 = sqrt(sum((T_sim1' - T_train).^2) ./ M);
disp(['训练集数据的RMSE为：', num2str(error1)])

% 计算测试集 RMSE
error2 = sqrt(sum((T_sim2' - T_test ).^2) ./ N);
disp(['测试集数据的RMSE为：', num2str(error2)])

%% 绘图
figure
plot(1: M, T_train, 'r-*', 1: M, T_sim1, 'b-o', 'LineWidth', 1)
legend('真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {'训练集预测结果对比'; ['RMSE=' num2str(error1)]};
title(string)
xlim([1, M])
grid

figure
plot(1: N, T_test, 'r-*', 1: N, T_sim2, 'b-o', 'LineWidth', 1)
legend('真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {'测试集预测结果对比'; ['RMSE=' num2str(error2)]};
title(string)
xlim([1, N])
grid

%% 相关指标计算
% R2
R1 = 1 - norm(T_train - T_sim1')^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test  - T_sim2')^2 / norm(T_test  - mean(T_test ))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

% MAE
mae1 = sum(abs(T_sim1' - T_train)) ./ M ;
mae2 = sum(abs(T_sim2' - T_test )) ./ N ;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

% MBE
mbe1 = sum(T_sim1' - T_train) ./ M ;
mbe2 = sum(T_sim2' - T_test ) ./ N ;

disp(['训练集数据的MBE为：', num2str(mbe1)])
disp(['测试集数据的MBE为：', num2str(mbe2)])

%% 绘制散点图

figure
sz = 50;
c = 'k';
figure
scatter(T_test, T_sim2, sz, c)
hold on
%plot(xlim, ylim, '--k')
% 淡蓝色
plot(xlim, ylim, '-', 'Color', [1, 1, 0.3], 'LineWidth', 2)% 实线，黑色，线宽为 2
xlabel('True value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
ylabel('Predicted value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
% xlim([min(T_test) max(T_test)])
% ylim([min(T_sim2) max(T_sim2)])
xlim([50 100])
ylim([50 100])
title({'SVM', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')]}, ...
             'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

%title(['SVM  Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')], 'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
% 添加框
box on;  % 开启边框

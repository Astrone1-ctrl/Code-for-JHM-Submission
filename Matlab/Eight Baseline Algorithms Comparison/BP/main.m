%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('train-A.xlsx');

%%  划分训练集和测试集
temp = randperm(480);

P_train = res(temp(1: 384), 1: 12)';
T_train = res(temp(1: 384), 13)';
M = size(P_train, 2);

P_test = res(temp(385: end), 1: 12)';
T_test = res(temp(385: end), 13)';
N = size(P_test, 2);

%%  数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%%  创建网络
net = newff(p_train, t_train, 5);

%%  设置训练参数
net.trainParam.epochs = 100;     % 迭代次数 
net.trainParam.goal = 1e-7;       % 误差阈值
net.trainParam.lr = 0.001;         % 学习率

%%  训练网络
net= train(net, p_train, t_train);

%%  仿真测试
t_sim1 = sim(net, p_train);
t_sim2 = sim(net, p_test );

%%  数据反归一化
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

%%  均方根误差
error1 = sqrt(sum((T_sim1 - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2 - T_test ).^2) ./ N);
%%  相关指标计算
%  R2
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test -  T_sim2)^2 / norm(T_test  - mean(T_test ))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

%  MAE
mae1 = sum(abs(T_sim1 - T_train)) ./ M ;
mae2 = sum(abs(T_sim2 - T_test )) ./ N ;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

%  MBE
mbe1 = sum(T_sim1 - T_train) ./ M ;
mbe2 = sum(T_sim2 - T_test ) ./ N ;

disp(['训练集数据的MBE为：', num2str(mbe1)])
disp(['测试集数据的MBE为：', num2str(mbe2)])

%  RMSE
disp(['训练集数据的RMSE为：', num2str(error1)])
disp(['测试集数据的RMSE为：', num2str(error2)])

%%  绘图
figure
plot(1: M, T_train, 'r-*', 1: M, T_sim1, 'b-o', 'LineWidth', 1)
legend('真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {strcat('训练集预测结果对比：', ['RMSE=' num2str(error1)])};
title(string)
xlim([1, M])
grid

figure
plot(1: N, T_test, 'r-*', 1: N, T_sim2, 'b-o', 'LineWidth', 1)
legend('真实值', '预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {strcat('测试集预测结果对比：', ['RMSE=' num2str(error2)])};
title(string)
xlim([1, N])
grid


%%  绘制散点图
% figure
% scatter(T_train, T_sim1, sz, c)
% hold on
% plot(xlim, ylim, '-k', 'LineWidth', 3)  % 实线，黑色，线宽为 2
% xlabel('训练集真实值');
% ylabel('训练集预测值');
% xlim([min(T_train) max(T_train)])
% ylim([min(T_sim1) max(T_sim1)])
% title('训练集预测值 vs. 训练集真实值')

sz = 50;
c = 'k';
figure
scatter(T_test, T_sim2, sz, c)
hold on
%plot(xlim, ylim, '--k')
% 淡蓝色
plot(xlim, ylim, '-', 'Color', [0.5, 0.7, 1], 'LineWidth', 2)% 实线，黑色，线宽为 2
xlabel('True value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
ylabel('Predicted value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
% xlim([min(T_test) max(T_test)])
% ylim([min(T_sim2) max(T_sim2)])
xlim([50 100])
ylim([50 100])
title({'BP', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')]}, ...
             'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
%title(['BP  Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')], 'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
% 添加框
box on;  % 开启边框




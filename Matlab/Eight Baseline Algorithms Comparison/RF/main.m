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

%% 训练模型
trees = 20;                                      % 决策树数目
leaf  = 15;                                        % 最小叶子数
OOBPrediction = 'on';                             % 打开误差图
OOBPredictorImportance = 'on';                    % 计算特征重要性
Method = 'regression';                            % 分类还是回归
net = TreeBagger(trees, p_train, t_train, 'OOBPredictorImportance', OOBPredictorImportance,...
      'Method', Method, 'OOBPrediction', OOBPrediction, 'minleaf', leaf);
importance = net.OOBPermutedPredictorDeltaError;  % 重要性

%% 仿真测试
t_sim1 = predict(net, p_train);
t_sim2 = predict(net, p_test );

%% 数据反归一化
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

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

%% 绘制误差曲线
figure
plot(1: trees, oobError(net), 'b-', 'LineWidth', 1)
legend('误差曲线')
xlabel('决策树数目')
ylabel('误差')
xlim([1, trees])
grid

%% 绘制特征重要性
figure
bar(importance)
legend('重要性')
xlabel('特征')
ylabel('重要性')

%% 相关指标计算
% R2
R1 = 1 - norm(T_train - T_sim1')^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test  - T_sim2')^2 / norm(T_test  - mean(T_test ))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

% MAE
mae1 = sum(abs(T_sim1' - T_train)) ./ M;
mae2 = sum(abs(T_sim2' - T_test )) ./ N;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

% MBE
mbe1 = sum(T_sim1' - T_train) ./ M ;
mbe2 = sum(T_sim2' - T_test ) ./ N ;

disp(['训练集数据的MBE为：', num2str(mbe1)])
disp(['测试集数据的MBE为：', num2str(mbe2)])

%% 绘制散点图
% sz = 25;
% c = 'b';
% 
% figure
% scatter(T_train, T_sim1, sz, c)
% hold on
% plot(xlim, ylim, '--k')
% xlabel('训练集真实值');
% ylabel('训练集预测值');
% xlim([min(T_train) max(T_train)])
% ylim([min(T_sim1) max(T_sim1)])
% title('训练集预测值 vs. 训练集真实值')
% 
% figure
% scatter(T_test, T_sim2, sz, c)
% hold on
% plot(xlim, ylim, '--k')
% xlabel('测试集真实值');
% ylabel('测试集预测值');
% xlim([min(T_test) max(T_test)])
% ylim([min(T_sim2) max(T_sim2)])
% title('测试集预测值 vs. 测试集真实值')
% 
% figure
% scatter(T_test, T_sim2, sz, c)
% hold on
% plot(xlim, ylim, '--k')
% xlabel('True value','fontsize',12,'FontName','Times New Roman');
% ylabel('Predicted value','fontsize',12,'FontName','Times New Roman');
% xlim([min(T_test) max(T_test)])
% ylim([min(T_sim2) max(T_sim2)])
% title('RF','fontsize',12,'FontName','Times New Roman')
% % 在图中添加 R2 值
% text_position_x = min(T_test) + 0.1 * (max(T_test) - min(T_test)); % 文本位置的 X 坐标
% text_position_y = max(T_sim2) - 0.1 * (max(T_sim2) - min(T_sim2)); % 文本位置的 Y 坐标
% text(text_position_x, text_position_y, ['R^2 = ', num2str(R2, '%.4f')], ...
%     'FontSize', 12, 'FontName', 'Times New Roman', 'Color', 'k');
sz = 50;
c = 'k';
figure
scatter(T_test, T_sim2, sz, c)
hold on
%plot(xlim, ylim, '--k')
% 淡蓝色
plot(xlim, ylim, '-', 'Color', [0.6, 1, 0.6], 'LineWidth', 2)% 实线，黑色，线宽为 2
xlabel('True value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
ylabel('Predicted value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold');
% xlim([min(T_test) max(T_test)])
% ylim([min(T_sim2) max(T_sim2)])
xlim([50 100])
ylim([50 100])
title({'RF', ...
       ['Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')]}, ...
             'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
%title(['RF  Test: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')], 'fontsize', 24, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
% 添加框
box on;  % 开启边框
% % 开启网格
% grid on;
% hold off;
% 在图中添加 R2 值
% text_position_x = min(T_test) + 0.1 * (max(T_test) - min(T_test)); % 文本位置的 X 坐标
% text_position_y = max(T_sim2) - 0.1 * (max(T_sim2) - min(T_sim2)); % 文本位置的 Y 坐标
% text(text_position_x, text_position_y, ['R^2 = ', num2str(R2, '%.4f')], ...
%     'FontSize', 12, 'FontName', 'Times New Roman', 'Color', 'k');
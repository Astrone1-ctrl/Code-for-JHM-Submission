%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('data.xlsx');

%%  数据分析
num_size = 0.8;                              % 训练集占数据集比例
outdim = 1;                                  % 最后一列为输出
num_samples = size(res, 1);                  % 样本个数
res = res(randperm(num_samples), :);         % 打乱数据集（不希望打乱时，注释该行）
num_train_s = round(num_size * num_samples); % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度

%% 设定K折交叉验证的参数
%调参地1
K_folds = 10;  % 设定K为5，可以根据需求调整
for k = 1:K_folds
cv = cvpartition(size(res, 1), 'KFold', K_folds);  % 创建K折划分

% 用于存储每一折的性能结果
R2_train_folds = zeros(K_folds, 1);
R2_test_folds = zeros(K_folds, 1);
RMSE_train_folds = zeros(K_folds, 1);
RMSE_test_folds = zeros(K_folds, 1);

% 遍历每一折进行训练和测试

%%  划分训练集和测试集
P_train = res(1: num_train_s, 1: f_)';
T_train = res(1: num_train_s, f_ + 1: end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1: end, 1: f_)';
T_test = res(num_train_s + 1: end, f_ + 1: end)';
N = size(P_test, 2);

    % %% 数据划分: 划分训练集和验证集
    % train_idx = cv.training(k);
    % test_idx = cv.test(k);
    % 
    % P_train = res(train_idx, 1:end-1)';
    % T_train = res(train_idx, end)';
    % P_test = res(test_idx, 1:end-1)';
    % T_test = res(test_idx, end)';

    % %% 数据归一化
    % [Pn_train, ps] = mapminmax(P_train, 0, 1);
    % [Tn_train, ts] = mapminmax(T_train, 0, 1);
    % Pn_test = mapminmax('apply', P_test, ps);
    % Tn_test = mapminmax('apply', T_test, ts);
    % 
    % %% 调用SSA优化算法
    % pop = 10;                           
    % Max_iteration = 50;                 
    % dim = 2;                            
    % lb = [0.001, 0.001];                
    % ub = [60, 60];                      
    % fobj = @(x) fun(x, Pn_train, Tn_train, Pn_test, T_test, ts);
    % [Best_pos, ~, ~] = SSA(pop, Max_iteration, lb, ub, dim, fobj);
    % 
    % % 获取最优正则化系数和核函数参数
    % Regularization_coefficient = Best_pos(1);
    % Kernel_para = Best_pos(2);
    % Kernel_type = 'rbf';
    % 
    % %% 训练模型并进行预测
    % [~, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    % T_sim_train = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_train);
    % T_sim_test = kelmPredict(Pn_train, OutputWeight, Kernel_type, Kernel_para, Pn_test);
    % 
    % % 反归一化
    % T_sim_train = mapminmax('reverse', T_sim_train, ts);
    % T_sim_test = mapminmax('reverse', T_sim_test, ts);
    % 
    % %% 计算误差
    % R2_train = 1 - norm(T_train - T_sim_train)^2 / norm(T_train - mean(T_train))^2;
    % R2_test = 1 - norm(T_test - T_sim_test)^2 / norm(T_test - mean(T_test))^2;
    % 
    % RMSE_train = sqrt(mean((T_sim_train - T_train).^2));
    % RMSE_test = sqrt(mean((T_sim_test - T_test).^2));

    % %% 存储每一折的结果
    % R2_train_folds(k) = R2_train;
    % R2_test_folds(k) = R2_test;
    % RMSE_train_folds(k) = RMSE_train;
    % RMSE_test_folds(k) = RMSE_test;

%% 归一化
[Pn_train ,ps]= mapminmax(P_train, 0, 1);
[Tn_train, ts]= mapminmax(T_train, 0, 1);
%测试集的归一化
Pn_test = mapminmax('apply', P_test, ps);
Tn_test = mapminmax('apply', T_test, ts);

%% 麻雀参数设置
%调参地2
pop=50; %种群数量
Max_iteration=20; %  设定最大迭代次数
dim = 2;% 维度为2，即优化两个参数，正则化系数 C 和核函数参数 S
lb = [0.0001,0.01];%下边界
ub = [300,200];%上边界
fobj = @(x) fun(x,Pn_train,Tn_train,Pn_test,T_test,ts);
[Best_pos,Best_score,SSA_curve]=SSA(pop,Max_iteration,lb,ub,dim,fobj); %开始优化
figure
plot(SSA_curve,'linewidth',1.5);
grid on;
xlabel('Iteration Times', 'FontName', 'Times New Roman', 'FontSize', 25);  % X轴标签
ylabel('Fitness Value', 'FontName', 'Times New Roman', 'FontSize', 25);     % Y轴标签
title('SSA Convergence Curve', 'FontName', 'Times New Roman', 'FontSize', 25); % 图标题

%% 获取最优正则化系数 C 和核函数参数 S
Regularization_coefficient = Best_pos(1);
Kernel_para = Best_pos(2);
Kernel_type = 'rbf';
%% 创建/训练
%调参地3
K = 400;                       % 弱回归器个数
%%  权重初始化
D = ones(1, M) / M;
%%  弱回归器回归
for i = 1 : K
    
%%  训练模型
    [~,OutputWeight] = kelmTrain(Pn_train,Tn_train,Regularization_coefficient,Kernel_type,Kernel_para);
    InputWeight = OutputWeight;
%%  仿真预测
    t_sim1(i, :) = kelmPredict(Pn_train,InputWeight,Kernel_type,Kernel_para,Pn_train);
    t_sim2(i, :) = kelmPredict(Pn_train,InputWeight,Kernel_type,Kernel_para,Pn_test);

%%  预测误差
    Error(i, :) = t_sim1(i, :) - Tn_train;

%%  调整D值
    weight(i) = 0;
    for j = 1 : M
        if abs(Error(i, j)) > 0.02
            weight(i) = weight(i) + D(i, j);
            D(i + 1, j) = D(i, j) * 1.1;
        else
            D(i + 1, j) = D(i, j);
        end
    end
    
%%  弱回归器i权重
    weight(i) = 0.5 / exp(abs(weight(i)));
    
%%  D值归一化
    D(i + 1, :) = D(i + 1, :) / sum(D(i + 1, :));
    
end

%%  强预测器预测
weight = weight / sum(weight);

%%  强回归器输出结果
T_sim1 = zeros(1, M);
T_sim2 = zeros(1, N);

for i = 1 : K
    output1 = (weight(i) * t_sim1(i, :));
    output2 = (weight(i) * t_sim2(i, :));
    
    T_sim1 = output1 + T_sim1;
    T_sim2 = output2 + T_sim2;
end

%%  数据反归一化
T_sim1 = mapminmax('reverse', T_sim1, ts);
T_sim2 = mapminmax('reverse', T_sim2, ts);
% T_sim1 = T_sim1';
% T_sim2 = T_sim2';

    %% 存储每一折的结果
    % R2_train_folds(k) = R2_train;
    % R2_test_folds(k) = R2_test;
    % RMSE_train_folds(k) = RMSE_train;
    % RMSE_test_folds(k) = RMSE_test;
end
%%  均方根误差
error1 = sqrt(sum((T_sim1 - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2 - T_test ).^2) ./ N);

%%  相关指标计算
%  R2
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test -  T_sim2)^2 / norm(T_test -  mean(T_test ))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

%  MAE
mae1 = sum(abs(T_sim1 - T_train)) ./ M ;
mae2 = sum(abs(T_sim2 - T_test )) ./ N ;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

%  MAPE
maep1 = sum(abs(T_sim1 - T_train)./T_train) ./ M ;
maep2 = sum(abs(T_sim2 - T_test )./T_test) ./ N ;

disp(['训练集数据的MAPE为：', num2str(maep1)])
disp(['测试集数据的MAPE为：', num2str(maep2)])

%  RMSE
RMSE1 = sqrt(sumsqr(T_sim1 - T_train)/M);
RMSE2 = sqrt(sumsqr(T_sim2 - T_test)/N);

disp(['训练集数据的RMSE为：', num2str(RMSE1)])
disp(['测试集数据的RMSE为：', num2str(RMSE2)])

%  MSE
MSE1 = mean((T_sim1 - T_train).^2);
MSE2 = mean((T_sim2 - T_test).^2);

disp(['训练集数据的MSE为：', num2str(MSE1)]);
disp(['测试集数据的MSE为：', num2str(MSE2)]);


%%  绘图
figure
plot(T_sim1,'-s','Color',[255 0 0]./255,'linewidth',1,'Markersize',5,'MarkerFaceColor',[250 0 0]./255)
hold on 
plot(T_train,'-o','Color',[150 150 150]./255,'linewidth',0.8,'Markersize',4,'MarkerFaceColor',[150 150 150]./255)
legend( 'SSA-KELM-Adaboost fits the training data','Actual analysis data','Location','NorthWest','FontName','Times New Roman');
title('SSA-KELM-Adaboost predicted results and true values','fontsize',12,'FontName','Times New Roman')
xlabel('Sample','fontsize',12,'FontName','Times New Roman');
ylabel('Data','fontsize',12,'FontName','Times New Roman');
xlim([1 M])
%-------------------------------------------------------------------------------------
figure
bar((T_sim1 - T_train)./T_train)   
legend('SSA-KELM-Adaboost training set relative error','Location','NorthEast','FontName','Times New Roman')
title('SSA-KELM-Adaboost training set relative error','fontsize',12,'FontName','Times New Roman')
ylabel('Error','fontsize',12,'FontName','Times New Roman')
xlabel('Sample','fontsize',12,'FontName','Times New Roman')
xlim([1 M]);
%-------------------------------------------------------------------------------------
figure
plot(T_sim2,'-s','Color',[0 0 255]./255,'linewidth',1,'Markersize',5,'MarkerFaceColor',[0 0 255]./255)
hold on 
plot(T_test,'-o','Color',[0 0 0]./255,'linewidth',0.8,'Markersize',4,'MarkerFaceColor',[0 0 0]./255)
legend('SSA-KELM-Adaboost predictive test set data','Actual analysis data','Location','NorthWest','FontName','Times New Roman');
title('SSA-KELM-Adaboost predicted results and true values','fontsize',12,'FontName','Times New Roman')
xlabel('Sample','fontsize',12,'FontName','Times New Roman');
ylabel('Data','fontsize',12,'FontName','Times New Roman');
xlim([1 N])
%-------------------------------------------------------------------------------------
figure
bar((T_sim2 - T_test )./T_test)   
legend('SSA-KELM-Adaboost test set relative error','Location','NorthEast','FontName','Times New Roman')
title('SSA-KELM-Adaboost test set relative error','fontsize',12,'FontName','Times New Roman')
ylabel('Error','fontsize',12,'FontName','Times New Roman')
xlabel('Sample','fontsize',12,'FontName','Times New Roman')
xlim([1 N]);



%% 绘制线性拟合图
%% 训练集拟合效果图
figure
plot(T_train,T_sim1,'o','Markersize',7);
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'SSA-KELM-AdaBoost', ...
       ['Training set: R^2 = ', num2str(R1, '%.2f'), ', RMSE = ', num2str(error1, '%.2f')]}, ...
      'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on ;h=lsline;
set(h,'LineWidth',2,'LineStyle','-','Color',[1 0 0])
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
%% 预测集拟合效果图
figure
plot(T_test,T_sim2,'o','Markersize',7);
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'SSA-KELM-AdaBoost', ...
       ['Test set: R^2 = ', num2str(R2, '%.2f'), ', RMSE = ', num2str(error2, '%.2f')]}, ...
      'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on ;h=lsline();
set(h,'LineWidth',2,'LineStyle','-','Color',[1 0 0])
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');
%% 求平均
R3=(R1+R2)./2;
error3=(error1+error2)./2;
%% 总数据线性预测拟合图
tsim=[T_sim1 T_sim2]';
S=[T_train,T_test]';
figure
plot(S,tsim,'o','Markersize',7);
xlabel('True value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value','fontsize',20,'FontName','Times New Roman', 'FontWeight', 'bold')
string1 = {'All samples set';['R^2=' num2str(R3)  '  RMSE=' num2str(error3)]};
title(string1,'FontSize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
hold on ;h=lsline();
set(h,'LineWidth',2,'LineStyle','-','Color',[1 0 0])
% 添加图例
legend('Data', 'Fit Line', 'Location', 'best', 'FontSize', 18, 'FontName', 'Times New Roman');






%% Training set fitting effect diagram
figure('Position', [100, 100, 500, 600])  % 500×500像素
plot(T_train, T_sim1, 'o', 'Markersize', 7);

% 大幅增加内部留白 - 调整坐标轴在图形内的位置
set(gca, 'Position', [0.20, 0.25, 0.65, 0.65]);  % 大幅增加四周留白
xlabel('True value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
ylabel('Predicted value', 'fontsize', 20, 'FontName', 'Times New Roman', 'FontWeight', 'bold')
title({'SSA-KELM-AdaBoost', ...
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
title({'SSA-KELM-AdaBoost', ...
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


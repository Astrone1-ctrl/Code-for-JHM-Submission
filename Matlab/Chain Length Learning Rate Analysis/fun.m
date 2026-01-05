%% 适应度函数
function fitness = fun(x, Pn_train, Tn_train, Pn_test, T_test, ts)
    Regularization_coefficient = x(1);
    Kernel_para = x(2);
    Kernel_type = 'rbf';
    
    %% 训练
    [TrainOutT, OutputWeight] = kelmTrain(Pn_train, Tn_train, Regularization_coefficient, Kernel_type, Kernel_para);
    
    %% 测试集预测
    InputWeight = OutputWeight;
    [TestOutT] = kelmPredict(Pn_train, InputWeight, Kernel_type, Kernel_para, Pn_test);
    
    %% 反归一化
    TestOutT = mapminmax('reverse', TestOutT, ts);
    
    %% 计算测试集的R²
    R2_test = 1 - sum((TestOutT - T_test).^2) / sum((T_test - mean(T_test)).^2);
    
    %% 适应度函数 = 1 - R²（因为SSA是最小化优化，我们希望最大化R²）
    fitness = 1 - R2_test;
    
end
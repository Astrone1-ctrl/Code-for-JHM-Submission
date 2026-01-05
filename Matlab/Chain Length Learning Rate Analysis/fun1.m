%%适应度函数
function  fitness = fun(x,Pn_train,Tn_train,Pn_test,T_test,ts)
Regularization_coefficient = x(1);
Kernel_para = x(2);
Kernel_type = 'rbf';
%% 训练
[TrainOutT,OutputWeight] = kelmTrain(Pn_train,Tn_train,Regularization_coefficient,Kernel_type,Kernel_para);
%% 训练集预测
InputWeight = OutputWeight;
[TestOutT] = kelmPredict(Pn_train,InputWeight,Kernel_type,Kernel_para,Pn_test);

%% 训练集均方误差
error = sqrt(mean((TrainOutT - Tn_train).^2));

%% 测试集均方误差
TestOutT = mapminmax('reverse',TestOutT,ts);
error1 = sqrt(mean((TestOutT - T_test).^2));


% 适应度函数
% fitness = (error + error1) /2;

fitness =error1;

end

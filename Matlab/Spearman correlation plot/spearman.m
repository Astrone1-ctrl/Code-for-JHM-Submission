% 读取数据
data = readtable('data.xlsx');

% 提取特征列
features = data{:, 1:12};  % 假设有12个特征
target = data{:, 13};  % 假设目标变量在第13列

% 标准化特征数据（Gram-Schmidt 对数据尺度敏感）
features_norm = normalize(features);

% Gram-Schmidt 正交化处理
[m, n] = size(features_norm);  % m是样本数，n是特征数
Q = zeros(m, n);  % 初始化正交矩阵Q
R = zeros(n, n);  % 初始化上三角矩阵R

for i = 1:n
    % 选择第i列特征
    v = features_norm(:, i);

    % 对于已经计算的每个列（j < i），进行投影
    for j = 1:i-1
        R(j, i) = Q(:, j)' * v;  % 计算投影系数
        v = v - R(j, i) * Q(:, j);  % 从v中去除投影分量
    end

    % 归一化处理
    R(i, i) = norm(v);  % 计算R的对角元素（特征的模）
    Q(:, i) = v / R(i, i);  % 计算正交化后的列
end

% 通过Gram-Schmidt正交化处理后的特征矩阵 Q
% 计算正交化后的特征的Spearman相关系数
rho = corr(Q, 'Type', 'Spearman');

% 创建颜色映射：蓝-白-红
cmap = [linspace(0, 1, 100)', linspace(0, 1, 100)', ones(100, 1);
        ones(100, 1), linspace(1, 0, 100)', linspace(1, 0, 100)'];

% 创建一个新图形窗口
figure('Position', [100, 100, 1200, 900]);

% 绘制热图
h = heatmap(rho, 'Colormap', cmap, 'ColorLimits', [-1 1]);

% 标注数值（相关系数）
h.CellLabelFormat = '%.2f';
% 将所有数值设置为黑色
h.CellLabelColor = 'black';  

% 设置字体为 Times New Roman
h.FontName = 'Times New Roman';
h.FontSize = 12;

% 固定的特征标签（不改变数量）
selected_feature_names = {'PFAS MW', 'Chain length', 'Pore size', 'Monovalent ion concentration', 'Divalent ion concentration', 'Zeta potential', 'RMS', 'Contact angle', 'LogD', 'pH', 'PFAS concentration', 'Pressure'};

% 设置轴标签为固定的特征名称
h.XDisplayLabels = selected_feature_names;
h.YDisplayLabels = selected_feature_names;

% 调整网格线条的可见性以增强视觉效果
h.GridVisible = 'on';



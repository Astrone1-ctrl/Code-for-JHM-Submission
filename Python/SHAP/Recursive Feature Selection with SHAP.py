import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV, RFE
from sklearn.preprocessing import StandardScaler

# 读取训练数据集
read_file1 = pd.read_excel("PFECA.xlsx")
read_file1.to_csv("PFECA.csv", index=None, header=True)
df1 = pd.DataFrame(pd.read_csv("PFECA.csv"))
data = pd.read_csv(r"PFECA.csv")
X = data.iloc[:, 1:]
Y = data.iloc[:, 0]

# 标准化处理
scaler = StandardScaler()
X_train = scaler.fit_transform(X)

# 构建随机森林回归器
RFC_ = RandomForestRegressor(n_estimators=70, max_depth=10, min_samples_split=2, min_samples_leaf=2, max_features='sqrt')

# 使用交叉验证递归特征消除（RFECV）得到最优的特征数量
selector = RFECV(RFC_, step=1, cv=5)
selector = selector.fit(X, Y)
optimal_feature_count = selector.n_features_

# 拟合模型并计算特征重要性
RFC_.fit(X, Y)
importances = RFC_.feature_importances_

# 使用递归特征消除（RFE）进行最终选择确定的特征数量
selector1 = RFE(RFC_, n_features_to_select=3, step=1)
selector1 = selector1.fit(X, Y)
X_wrapper1 = selector1.transform(X)

# 使用最优特征训练模型并计算得分
score = cross_val_score(RFC_, X_wrapper1, Y, cv=10).mean()

# 将结果保存到Excel文件中
results = pd.DataFrame({
   'Feature Importance': importances,
   'Selected': selector1.support_
 })
results.to_excel('results-HP.xlsx', index=False)

# 创建解释器
explainer = shap.Explainer(RFC_)

# 计算SHAP值
shap_values = explainer.shap_values(X)

# 创建一个DataFrame
df_shap_values = pd.DataFrame(shap_values, columns=X.columns)

# 保存到Excel文件中
df_shap_values.to_excel('shap_values_PFECA.xlsx', index=False)

# 创建一个特征名称列表并排序
#features = ['MOF type', 'Filler loading', 'MOF size', 'MOF pore diameter',
   #         'BET surface area', 'Polymer type', 'MinAbsEStateIndex', 'qed',
 #           'Kappa3', 'SlogP_VSA5', 'EState_VSA8', 'Pressure',
#            'Temperature', 'Proportion of CO2']
#features.sort()

# 从DataFrame中获取特征名称
features = df_shap_values.columns.tolist()
# 使用排序后的特征名称列表绘制SHAP值
shap.summary_plot(shap_values, X, feature_names=features, show=False)
# 绘制SHAP值
# shap.summary_plot(shap_values, X)

# 设置全局字体
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.weight'] = 'bold'
matplotlib.rcParams['axes.labelweight'] = 'bold'

# 创建一个新的figure，并设置其大小(宽，长)
fig, ax = plt.subplots(figsize=(25, 10))

# 使用SHAP的summary_plot函数，传入matplotlib的axes对象 条形图
# shap.summary_plot(shap_values, X, plot_type="bar", show=False)

shap.summary_plot(shap_values, X, show=False)

# 设置坐标轴的标签  weight='bold'字体加粗
ax.set_xlabel("PFECA SHAP Value", fontsize=30, fontweight='bold', fontname='Times New Roman')
# ax.set_ylabel("Features", fontsize=18)

# 更改特征的字体大小  labelrotation=90旋转度数
ax.tick_params(axis='y', labelsize=20)  # 'y'表示垂直轴，labelsize是字体大小
ax.tick_params(axis='x', labelsize=15)  # 'x'表示更改x轴的字体大小
# ax.tick_params(axis='both', labelsize=12)  # 'both'表示同时更改x轴和y轴，labelsize是字体大小

# 设置特征的名称
# features = ['MOF type', 'MOF loading', 'MOF size', 'MOF pore diameter',
 #           'BET surface area', 'Polymer type', 'MinAbsEStateIndex', 'qed',
  #          'Kappa3', 'SlogP_VSA5', 'EState_VSA8', 'Pressure',
  #          'Temperature', 'Proportion of CO2']
#ax.set_yticklabels(features)

# 保存图像，设置分辨率
plt.savefig('shap_plot_PFECA.png', dpi=300, bbox_inches='tight')
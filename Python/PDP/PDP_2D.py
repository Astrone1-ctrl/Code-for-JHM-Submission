import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from pdpbox import pdp
import matplotlib.pyplot as plt
from matplotlib import rcParams
import itertools

# 设置字体为 Times New Roman
rcParams['font.family'] = 'Times New Roman'
# 1. 读取训练数据集
read_file1 = pd.read_excel("data.xlsx")  # 读取 Excel 文件
read_file1.to_csv("data.csv", index=None, header=True)  # 转换为 CSV
data = pd.read_csv("data.csv")  # 读取 CSV 文件

# 2. 分离特征和目标变量
X = data.iloc[:, 1:]  # 特征数据（假设目标变量在第一列）
Y = data.iloc[:, 0]  # 目标变量

# 3. 训练模型
model = RandomForestRegressor(n_estimators=100, random_state=42)  # 设置随机种子以便复现结果
model.fit(X, Y)

# 4. 定义特征组合
# 选择你想要用来生成PDP图的特征组合
feature_combinations = list(itertools.combinations(X.columns, 2))

# 6. (可选) 循环生成一维 PDP 图
for feature_to_plot in X.columns:
    pdp_isolate = pdp.pdp_isolate(
        model=model,
        dataset=data,
        model_features=X.columns,
        feature=feature_to_plot
    )
    # 绘制PDP图
    fig, axes = pdp.pdp_plot(pdp_isolate, feature_to_plot)

    # 获取 'pdp_ax' 轴对象
    ax = axes['pdp_ax']  # 这里从字典中获取 'pdp_ax' 对象

    # 设置坐标轴标签字体，调整为 28 号字体
    ax.set_xlabel(feature_to_plot, fontsize=42, fontweight='bold', family='Times New Roman')
    ax.set_ylabel('Partial Dependence', fontsize=42, fontweight='bold', family='Times New Roman')

    # 增加标题，调整为 28 号字体
    plt.title(f'Partial Dependence Plot for {feature_to_plot}', fontsize=28, fontweight='bold', family='Times New Roman')

    # 设置坐标轴的字体大小为 28
    ax.tick_params(axis='both', labelsize=28)

    # 设置坐标轴刻度的字体为 Times New Roman
    for label in ax.get_xticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontsize(28)
    for label in ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontsize(28)

    # 增加网格线，并调整透明度和样式
    ax.grid(True, linestyle='--', alpha=0.7)

    # 隐藏默认的 "number of unique grid points" 信息
    for ax_child in ax.get_children():
        if isinstance(ax_child, plt.Text):  # 查找 plt.Text 对象
            ax_child.set_visible(False)  # 隐藏该文本对象

    # 调整图像布局，使其更加紧凑，避免标签重叠
    plt.tight_layout()

    # 显示图形
    plt.show()

# 5. 循环生成二维PDP图
for feature_1, feature_2 in feature_combinations:
    # 创建二维 PDP
    pdp_interact = pdp.pdp_interact(
        model=model,
        dataset=data,
        model_features=X.columns,
        features=[feature_1, feature_2]
    )

    # 绘制二维PDP图
    fig, axes = pdp.pdp_interact_plot(
        pdp_interact_out=pdp_interact,
        feature_names=[feature_1, feature_2],
        plot_type='contour'  # 等高线图
    )

    # 设置图形大小
    fig.set_size_inches(12, 12)

    # 删除右上角的默认标题
    if fig._suptitle is not None:  # 检查是否存在默认标题
        fig._suptitle.remove()  # 彻底移除默认标题

    # 设置坐标轴标签字体，调整为 28 号字体
    axes['pdp_inter_ax'].set_xlabel(feature_1, fontsize=42, fontweight='bold', family='Times New Roman')
    axes['pdp_inter_ax'].set_ylabel(feature_2, fontsize=42, fontweight='bold', family='Times New Roman')

    # 设置坐标轴的字体大小为 28
    axes['pdp_inter_ax'].tick_params(axis='both', labelsize=28)

    # 设置坐标轴刻度的字体为 Times New Roman
    for label in axes['pdp_inter_ax'].get_xticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontsize(36)
    for label in axes['pdp_inter_ax'].get_yticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontsize(36)

    # 设置颜色条字体大小
    try:
        # 尝试从 axes 字典中获取颜色条
        if 'contour_ax' in axes:
            cbar = axes['contour_ax'].collections[0].colorbar
        else:
            # 如果 'contour_ax' 不存在，尝试通过 plt.gcf() 获取颜色条
            cbar = plt.gcf().axes[-1].collections[0].colorbar

        # 设置颜色条刻度标签字体大小
        cbar.ax.tick_params(labelsize=36)
        for label in cbar.ax.get_yticklabels():  # 设置颜色条刻度标签字体为 Times New Roman
            label.set_fontname('Times New Roman')
            label.set_fontsize(36)
    except (KeyError, AttributeError, IndexError) as e:
        # 如果无法获取颜色条，打印警告信息
        print(f"Warning: Could not find colorbar for features {feature_1} and {feature_2}. Error: {e}")

    # 增加网格线，并调整透明度和样式
    #axes['pdp_inter_ax'].grid(True, linestyle='--', alpha=0.7)

    # 调整图像布局，使其更加紧凑，避免标签重叠
    plt.tight_layout()

    # 显示图形
    plt.show()






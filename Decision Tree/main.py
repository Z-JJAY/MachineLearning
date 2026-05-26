'''
DT: 葡萄酒品质预测
    红：1599 个样本数据
    白：4898 个样本数据

    12 个属性：
    quality 质量(评分由低到高 0 - 10)
    fixed acidity 非挥发性酸度
    volatile acidity 挥发性酸度（太高的酸度会导致红酒味道变差）
    citric acid 柠檬酸（少量的柠檬酸能增加红酒的鲜度）
    residual sugar  残糖（酒精发酵后未被发酵而残余的糖分）
    chlorides  氯化物（普通酒中的盐分）
    free sulfur dioxide 游离二氧化硫（能防止微生物和被氧化）
    total sulfur dioxide   总二氧化硫（包含游离二氧化硫和结合二氧化硫；如果游离二氧化硫浓度超过50 ppm的话，就能从红酒中感受到二氧化硫的味道）
    density 密度（水的密度，即水减去酒精和糖的容量后计算得到）
    pH  酸碱度（0表示强酸性，14表示强碱性；大部分集中在3–4之间）
    sulphates   硫酸盐（一种会产生二氧化硫添加剂，有抗菌剂和抗氧化剂的作用）
    alcohol 酒精度
'''
import numpy as np  # 数据处理包
import pandas as pd  # 文件读取包
import matplotlib.pyplot as plt  # 数据可视化包

from sklearn.tree import DecisionTreeClassifier  # 决策树分类器
from sklearn.model_selection import train_test_split  # 数据划分函数
from sklearn.metrics import accuracy_score  # 精确度，模型评分机制

# --------------------------
#      数据准备、预处理
# --------------------------
df_redwine = pd.read_csv('./winequality-red.csv', sep=';')
df_whitewine = pd.read_csv('./winequality-white.csv', sep=';')

# print(df_redwine.head())
# print(df_whitewine.head())

# 规范命名
# 将两个数据集中不规范的命名进行修改
df_redwine.rename(columns={'fixed acidity': 'fixed_acidity'}, inplace=True)
df_redwine.rename(columns={'volatile acidity': 'volatile_acidity'}, inplace=True)
df_redwine.rename(columns={'citric acid': 'citric_acid'}, inplace=True)
df_redwine.rename(columns={'residual sugar': 'residual_sugar'}, inplace=True)
df_redwine.rename(columns={'total sulfur dioxide': 'total_sulfur_dioxide'}, inplace=True)
df_redwine.rename(columns={'free sulfur dioxide': 'free_sulfur_dioxide'}, inplace=True)

df_whitewine.rename(columns={'fixed acidity': 'fixed_acidity'}, inplace=True)
df_whitewine.rename(columns={'volatile acidity': 'volatile_acidity'}, inplace=True)
df_whitewine.rename(columns={'citric acid': 'citric_acid'}, inplace=True)
df_whitewine.rename(columns={'residual sugar': 'residual_sugar'}, inplace=True)
df_whitewine.rename(columns={'total sulfur dioxide': 'total_sulfur_dioxide'}, inplace=True)
df_whitewine.rename(columns={'free sulfur dioxide': 'free_sulfur_dioxide'}, inplace=True)

# print(df_redwine.info())
# print(df_whitewine.info())

# 合并数据集
color_red = np.repeat('red', df_redwine.shape[0])
color_white = np.repeat('white', df_whitewine.shape[0])
df_redwine['color'] = color_red
df_whitewine['color'] = color_white

df_wine = df_redwine.append(df_whitewine)
# print(df_wine.info())
# ------------------------------
#           数据可视化
# ------------------------------
'''
    在生活当中，对葡萄酒的平衡起着关键性影响的元素包括：甜度、酸度、果味、酒精;
    a. residual_sugar：残留糖分较高的葡萄酒，甜度就高，尝起来会有甜腻的口感，但是如果糖分不足会使得葡萄酒变得尖酸干涩难以下咽。
    b. pH：葡萄酒的 pH 值，反映的是葡萄酒的酸的强度。pH 值越低，酸度越强，呈现出来的口感则越清脆鲜活。
    c. alcohol：过高的酒精度会给喉咙带来烧灼感。 
    
    以直方图的形式以下问题：
    a. 口感较甜（残糖多）的葡萄酒是否评分更高？
    b. 什么水平的酸度（pH 值）代表的葡萄酒品质更好？
    c. 酒精含量高的葡萄酒是否品质更好？   
'''
# 获取残留糖分的中位数
sugar_median = df_wine.residual_sugar.median()

# 选择残留糖分小于中位数的样本
sugar_low = df_wine.query('residual_sugar < @sugar_median')

# 选择残留糖分大于等于中位数的样本
sugar_high = df_wine.query('residual_sugar >= @sugar_median')

# 获取低糖分组和高糖分组的平均质量评分
mean_sugar_low = sugar_low.quality.mean()
mean_sugar_high = sugar_high.quality.mean()

print("低糖分的平均质量：", mean_sugar_low)
print("高糖分的平均质量：", mean_sugar_high)

# # 残余糖分与质量间的直方图
# plt.rcParams['font.family'] = 'SimHei'  # 设置字体系列为黑体，解决plt中中文显示问题
#
# locations = [1, 2]  # 定义条柱的 x 坐标位置
# sugar_heights = [mean_sugar_low, mean_sugar_high]  # 定义条柱的高度
# sugar_labels = ['低糖分', '高糖分']  # 定义条柱的标签
#
# plt.bar(locations, sugar_heights, tick_label=sugar_labels)  # 绘制直方图
# plt.title('不同残余糖含量葡萄酒的平均质量')  # 设置标题
# plt.xlabel('残余糖含量')  # 设置x轴名称
# plt.ylabel('平均质量')  # 设置y轴名称
#
# plt.show()
# plt.savefig('./winequality_sugar.png', dpi=300)


print(df_wine.pH.describe())
# count    6497.000000
# mean        3.218501
# std         0.160787
# min         2.720000
# 25%         3.110000
# 50%         3.210000
# 75%         3.320000
# max         4.010000
# Name: pH, dtype: float64

# 连续特征分桶
bin_edges = [2.72-0.1, 3.11, 3.21, 3.22, 4.01]
bin_names = ['high', 'med_high', 'medium', 'low']

df_wine['acidity_levels'] = pd.cut(df_wine['pH'], bin_edges, labels=bin_names)

df_groups = df_wine.groupby('acidity_levels')['quality'].mean() # 每个酸度水平的平均质量
# print(df_groups)

# 创建一个不同酸度水平的平均质量列表，用于设置条柱的高度
df_groups = [
    df_groups['high'],
    df_groups['med_high'],
    df_groups['medium'],
    df_groups['low']
]

# 画统计直方图，质量 - pH
# locs = [1, 2, 3, 4]
# levels = ['high', 'median_high', 'medium', 'low']
#
# plt.rcParams['font.family'] = 'SimHei'
# plt.bar(locs, df_groups, tick_label=levels)  # 绘制直方图
# plt.title('不同酸度等级的平均质量')
# plt.xlabel('酸度等级')
# plt.ylabel('平均质量')
#
# plt.show()
# plt.savefig('./winequality_pH.png',dpi=300)


# 获取酒精含量的中位数
alcohol_median = df_wine['alcohol'].median()

# 通过中位数将葡萄酒样本分为酒精含量低和酒精含量高两组
low = df_wine.query('alcohol < {}'.format(alcohol_median))
high = df_wine.query('alcohol >= {}'.format(alcohol_median))

# 获取低酒精度分组和高酒精度分组的平均质量
mean_quality_low = low['quality'].mean()
mean_quality_high = high['quality'].mean()

print("酒精含量低的质量：", mean_quality_low)
print("酒精含量高的质量：", mean_quality_high)

# # 绘制直方图
# locations = [1, 2]  # 定义条柱的 x 坐标位置
# heights = [mean_quality_low, mean_quality_high]  # 设置条柱的高度
# labels = ['Low', 'High']
#
# plt.rcParams['font.family'] = 'SimHei'
# plt.bar(locations, heights, tick_label=labels)  # 绘制直方图
# plt.title('不同酒精含量等级的平均质量')
# plt.xlabel('酒精含量')
# plt.ylabel('平均质量')
#
# plt.show()
# plt.savefig('./winequality_alcohol.png',dpi=300)
'''
    高糖分酒的质量评分更高
    酸度越低，质量评分越高
    高浓度酒精的质量评分更高
'''

# 进行值替换，将新创建的特征 color 和 acidity_levels 的值用数字替换
df_wine.color.replace(to_replace=dict(red=1, white=2), inplace=True)

df_wine.acidity_levels.replace(
    to_replace=dict(high=1, med_high=2, medium=3, low=4),
    inplace=True
)

y = df_wine['quality']
x = df_wine.drop(['quality'],axis=1) # 删除标签列

train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.2, random_state=42)

# -------------------
#      训练、评估
# -------------------
model_tree1 = DecisionTreeClassifier(criterion='gini', max_depth=20, min_samples_split=3)
model_tree2 = DecisionTreeClassifier(criterion='entropy', max_depth=20, min_samples_split=3)
# min_samples_split: 一个节点至少要有多少个样本，才允许继续分裂

model_tree1.fit(train_x, train_y)
model_tree2.fit(train_x, train_y)

preds1 = model_tree1.predict(test_x)
preds2 = model_tree2.predict(test_x)
# print('preds1:',preds1)

print('参数 criterion 为 gini 的准确率：', accuracy_score(preds1, test_y))
print('参数 criterion 为 entropy 的准确率：', accuracy_score(preds2, test_y))

'''
    本实验最终以两种方式的决策树算法进行训练和测试，准确率在 0.5 至 0.7 之间。
    在决策树分类算法中，信息熵对不纯度更加敏感，对不纯度的惩罚最强，
    但是在实际使用中，信息熵和基尼系数的效果基本相同。
    基尼系数在计算时计算速度较快，因为其计算不涉及对数。
    另外，因为信息熵对不纯度更加敏感，所以信息熵作为指标时，决策树的生长会更加“精细”，因此对于高维数据或者噪音较多的数据，信息熵更容易过拟合。
    反之，基尼系数在这种情况下效果往往更好，但这并不是绝对的。
'''
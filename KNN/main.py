'''
    分类：良性 / 恶性肿瘤的预测应用
    569 个样本数据：357 个良性样本，212 个恶性样本；8：2 划分数据集
    32 个属性
        id : 编号
        diagnosis: 诊断结果(M:恶性 /B:良性)
        剩下 30 个特征分为 3 组， 每组是计算出来的 10 个特征的均值、标准差、最差值:
            radius: 半径
            texture: 纹理
            perimeter: 周长
            area： 面积
            smoothness: 平滑程度
            compactness： 紧密度
            convavity： 凹度
            concave points：凹缝
            symmetry：对称性
            fractal dimension：分形维数

    1. 观察数据集：加载、分布情况、是否有缺失值
    2. 数据可视化：热力图 - 得到特征之间的相关性图，去除相关性高的特征，只取其中一个为代表
                 提高模型准确率、减少运行时间
    3. 数据预处理：补充缺失值、KNN 使用数值型，需要将标签类型进行改变、标准化
    4. 数据集划分
    5. 模型训练
    6. 模型评估
'''
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns # 数据可视化

from sklearn.neighbors import KNeighborsClassifier # KNN 分类
from sklearn.preprocessing import StandardScaler # 数据标准化
from sklearn.model_selection import train_test_split # 数据划分
from sklearn.metrics import accuracy_score # 评分指标：准确率
from sklearn.datasets import load_breast_cancer # 乳腺癌数据集

# ----------------------------
#        数据准备、预处理
# ----------------------------
train = pd.read_csv('./data/wdbc.data')
# print(train.head())
# print(train.isnull().sum()) # 缺失值检查

train = train.drop('id',axis = 1) # 删除 id
train.diagnosis.replace(to_replace = dict(M=1, B=0), inplace=True) # 标签值替换成数值型

# print(train.describe()) # 统计数据

# -----------------------------
#  数据可视化 热力图查看特征相关性
# -----------------------------
# features_mean = list(train.columns[1:11])
# features_se = list(train.columns[11:21])
# features_worst = list(train.columns[21:31])
#
# plt.rcParams['font.family'] = ['SimHei']
# plt.figure(figsize = (12,10))
# sns.heatmap(train[features_mean].corr(), cmap='pink', annot=True, linewidths=0.5,)
# plt.title('平均值相关性热力图',fontsize = 20)
# plt.savefig('./data/wdbc_corr_mean.png')
# plt.show()
#
# plt.figure(figsize = (12,10))
# sns.heatmap(train[features_se].corr(), cmap='pink', annot=True, linewidths=0.5,)
# plt.title('标准差相关性热力图',fontsize = 20)
# plt.savefig('./data/wdbc_corr_se.png')
# plt.show()
#
# plt.figure(figsize = (12,10))
# sns.heatmap(train[features_worst].corr(), cmap='pink', annot=True, linewidths=0.5,)
# plt.title('最差值相关性热力图',fontsize = 20)
# plt.savefig('./data/wdbc_corr_worst.png')
# plt.show()

'''
    关联性越高：颜色越浅，值越接近 1，反之相关性越低，值越接近 0；
    fig 1： radius_mean、perimeter_mean、area_mean 这三个属性相互之间的相关性非常高
            compactness_mean、concavity_mean、concave_points_mean 这三个属性相互之间的相关性也很高
            选取 radius_mean、compactness_mean 作为代表，删除其余属性
    fig 2:  radius_se、perimeter_se、area_se 这三个属性相互之间相关性较高
            concavity_se 与 compactness_se 之间相关性较高
            选取 radius_se、concavity_se 作为代表，删除其余属性
    fig 3:  radius_worst、perimeter_worst、area_worst 这三个属性之间相关性较高
            compactness_worst、concavity_worst、concave_points_worst 这三个属性之间相关性也很高
            选取 radius_worst、compactness_worst 作为代表，删除其余属性
    进行上述特征选择后，在原有的 30 个特征中只保留了 19 个特征
'''
# 需要删除的高相关特征
feature_clear = [
    'perimeter_mean', 'area_mean', 'concavity_mean', 'concave_points_mean',
    'perimeter_se', 'area_se', 'concavity_se',
    'perimeter_worst', 'area_worst', 'concavity_worst', 'concave_points_worst'
]

train.drop(feature_clear, axis=1, inplace=True)

y = train['diagnosis'] # label
x = train.drop(['diagnosis'],axis=1) # 删除标签列

# ---------------------
#       数据标准化
# ---------------------
std = StandardScaler()
x = std.fit_transform(x)

# ---------------------
#       数据集划分
# ---------------------
train_x, test_x, train_y, test_y = train_test_split(x, y, test_size = 0.2, random_state = 42)
print('shape:')
print(train_x.shape, test_x.shape, train_y.shape, test_y.shape)
# (455, 19) (114, 19) (455,) (114,)

# ---------------------
#        训练、评估
# ---------------------
knn_1 = KNeighborsClassifier(n_neighbors=3)
knn_2 = KNeighborsClassifier(n_neighbors=9)
knn_3 = KNeighborsClassifier(n_neighbors=13)
knn_4 = KNeighborsClassifier(n_neighbors=17)
knn_5 = KNeighborsClassifier(n_neighbors=19)

knn_1.fit(train_x, train_y)
knn_2.fit(train_x, train_y)
knn_3.fit(train_x, train_y)
knn_4.fit(train_x, train_y)
knn_5.fit(train_x, train_y)

y_pred_1 = knn_1.predict(test_x)
y_pred_2 = knn_2.predict(test_x)
y_pred_3 = knn_3.predict(test_x)
y_pred_4 = knn_4.predict(test_x)
y_pred_5 = knn_5.predict(test_x)

# 评分
n_neighbors_num = [3, 5, 13, 17, 19]

score = [
    accuracy_score(test_y, y_pred_1),
    accuracy_score(test_y, y_pred_2),
    accuracy_score(test_y, y_pred_3),
    accuracy_score(test_y, y_pred_4),
    accuracy_score(test_y, y_pred_5)
]

for ind, k in enumerate(n_neighbors_num):
    print("参数 n_neighbors 为 %d 时的准确率为: %f" % (k, score[ind]))

plt.plot(n_neighbors_num, score, color='r', label='accuracy_score',
         marker='.', markersize=10)  # 绘制折线图

plt.xticks(np.arange(1, 20, 2))  # 设置x轴刻度
plt.title('Model_score')         # 设置标题
plt.xlabel('K')                # 设置x轴标签
plt.ylabel('score')              # 设置y轴标签

plt.show()
plt.savefig('auc_k.png')

'''
    本实验中参数 n_neighbors 为 13 时，
    KNN 算法模型对样本数据预测的准确率明显要高。
    因为在 KNN 算法中，K 值选择过小，得到的近邻数过少，会降低分类精度，同时也会放大噪声数据的干扰；但 K 值选择过大的话，会使其近似误差又会增大，此时与输入较远的实例也会对预测起作用，使预测发生错误。
'''
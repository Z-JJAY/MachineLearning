'''
SVM 分类: 预测心脏病
          303 个样本 14 个属性

'''
from sklearn.svm import SVC, SVR
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

import pandas as pd

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ["age","sex","cp","trestbps","chol","fbs","restecg",
           "thalach","exang","oldpeak","slope","ca","thal","target"]
# -------------------
#       数据准备
# -------------------
train = pd.read_csv(url, names=columns)
# print(df.head())
# print(train.info())
# print(train.describe())

# 数据可视化 - 连续数据分桶有助于减少算法时间开销、空间开销，对于异常数据有鲁棒性
# 年龄
# plt.rcParams['font.family'] = 'SimHei'  # 解决 Matplotlib 绘图显示中文的问题
# pd.crosstab(train.age, train.target).plot(kind="bar", figsize=(20,8))
# plt.xlabel("年龄")  # x轴
# plt.ylabel("样本数")  # y轴
# plt.show()
# plt.savefig('age.png', dpi=300)
# '''
#     分为老年人、中年人、年轻人三个阶段
# '''
#
# minAge = min(train.age)       # 求年龄最小值
# maxAge = max(train.age)       # 求年龄最大值
# meanAge = train.age.mean()    # 求年龄均值
#
# print('Min Age : ', minAge)
# print('Max Age : ', maxAge)
# print('Mean Age : ', meanAge)

# 年龄分桶并画图
young_ages = train[(train.age >= 29) & (train.age < 40)]
middle_ages = train[(train.age >= 40) & (train.age < 55)]
elderly_ages = train[(train.age >= 55)]

print('Young Ages :', len(young_ages))
print('Middle Ages :', len(middle_ages))
print('Elderly Ages :', len(elderly_ages))

plt.figure(figsize=(12,6))  # 创建画布，设置大小

sns.barplot(
    x=['年轻人','中年人','老年人'],
    y=[len(young_ages), len(middle_ages), len(elderly_ages)]
)

plt.xlabel('年龄分组')
plt.ylabel('年龄统计')
plt.show()
plt.savefig('ages_bin.png')
'''
Tatanic：预测是否存活
    891 个样本数据
    12 个特征:
        Passengerid: 样本编号
        Pclass: 舱位等级 (一等舱/二等舱/三等舱)
        Name: 乘客姓名
        Sex: 性别 (Male/Female)
        Age: 年龄
        Sibsp：兄弟姐妹人数
        Parch: 父母子女人数
        Ticket：船票信息 (记载座位号)
        Fare： 票价
        Cabin： 货舱
        Embarked： 登船港口
        Survived: 是否幸存 (1/0) - Label
    8：2 分成训练集和测试集
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split # 数据划分函数
from sklearn.preprocessing import StandardScaler # 数据标准化
from sklearn.linear_model import LinearRegression, LogisticRegression  # 逻辑回归模型

import warnings
warnings.filterwarnings('ignore') # 忽略警告

# --------------
#    数据准备
# --------------
train = pd.read_csv('./data/train.csv') # (891, 12)
# print(train.head())
print(train.info())  # 缺失值情况
print(train.describe()) # 统计值情况

# --------------
#    数据分析
# --------------
plt.rcParams['font.family'] = 'SimHei'  # 设置字体为黑体，解决 plt 中文显示问题
plt.figure(figsize=(10, 8))             # 图的长度和宽度的参数

# 获取 Cabin 有值的数量，并对 Survived 里获救和遇难的计数
Survived_cabin = train.Survived[pd.notnull(train.Cabin)].value_counts()

# 获取 Cabin 为空的数量，并相对于 Survived 里获救和遇难的计数
Survived_nocabin = train.Survived[pd.isnull(train.Cabin)].value_counts()

# 把获取的数据合成新的 DataFrame 数据
df = pd.DataFrame({
    u'有Cabin': Survived_cabin,
    u'无Cabin': Survived_nocabin
})

df = df.transpose()  # 对新的 DataFrame 数据进行转置

df.plot(kind='bar', stacked=True)  # 数据堆叠柱状图
plt.xlabel(u"有无 abin", size=15, rotation=0)  # X轴标签
plt.ylabel(u"人数", size=15)                   # Y轴标签
plt.title(u"按 Cabin 有无来统计获救/遇难人数", size=15)  # 标题
plt.legend((u"未获救", u"获救"), loc='best')   # 图例
# plt.show()
# plt.savefig('cabin.png', dpi=300, bbox_inches='tight')

# 通过观察直方图，有 cabin 信息的获救概率明显大于无 cabin 信息，所以将 cabin 制作成一列类别特征
train.loc[(train.Cabin.notnull()), 'Cabin'] = 'Yes'
train.loc[(train.Cabin.isnull()), 'Cabin'] = 'No'

# 对于 Age 这列特征，缺失值的个数并不是特别多，可以使用此列特征的 mean 代替缺失值
train.Age.fillna(train.Age.mean(), inplace=True)

# 对于 Embarked 这列特征的缺失值，可以进行众数的填充
train.Embarked.fillna(train.Embarked.mode()[0], inplace=True)
# train.isnull().sum()[train.isnull().sum() > 0]

# Passengerid 这一列并不是特征属性，而是一个数据集的样本编号，数据处理时要删除
train.drop('PassengerId', axis=1, inplace=True)

# 由于逻辑回归模型中需要使用数值型的特征数据，对于 Name、Ticket 两个文本特征，删掉
train.drop(['Name','Ticket'], axis=1, inplace=True)

# 独热编码解决了分类器不好解决属性数据的问题，将 Embarked、Sex、Pclass 三个离散特征和处理后的 Cabin 特征进行独热编码
dummies_Cabin = pd.get_dummies(train.Cabin, prefix='Cabin')
dummies_Embarked = pd.get_dummies(train.Embarked, prefix='Embarked')
dummies_Sex = pd.get_dummies(train.Sex, prefix='Sex')
dummies_Pclass = pd.get_dummies(train.Pclass, prefix='Pclass')

train = pd.concat([train, dummies_Cabin, dummies_Embarked, dummies_Sex, dummies_Pclass], axis=1)
train.drop(['Pclass', 'Sex', 'Cabin', 'Embarked'], axis=1, inplace=True)

# 取标签，删特征中的标签
y = train.Survived
X = train.drop('Survived', axis=1)

# 数据标准化，降低计算量
std = StandardScaler()
X['Age'] = std.fit_transform(X['Age'].values.reshape(-1, 1))
X['Fare'] = std.fit_transform(X['Fare'].values.reshape(-1, 1))
# print(X.head())

# ----------------
#    数据集划分
# ----------------
train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2)
print('shape:')
print(train_X.shape, train_y.shape, test_X.shape, test_y.shape)

# ------------------
#   训练、应用、评估
# ------------------
model_1 = LogisticRegression(C=1.0, tol=1e-6) # C:正则化强度倒数，tol：停止迭代的容忍度
model_2 = LogisticRegression(C=1.0, tol=1e-6, solver='sag')

model_1.fit(train_X, train_y)
model_2.fit(train_X, train_y)

print('model_1 prediction:')
print(model_1.predict(test_X))
print('model_2 prediction:')
print(model_2.predict(test_X))

print('model_1 score:')
print(model_1.score(test_X, test_y))
print('model_2 score:')
print(model_2.score(test_X, test_y))
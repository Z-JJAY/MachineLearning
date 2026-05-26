'''
    随机森林：个人年收入数据分类，预测个人年收入是否大于 5 w
    训练：32561 个样本数据
    测试：16282 个样本数据
    14 个属性 + 1 个标签
    age	            年龄	数值型
    workclass	    工作类型（私企/政府等）类别型
    fnlwgt          样本权重（人口代表性） 数值型
    education	    学历（如 Bachelor）	类别型
    education-num	学历对应的数值等级	    数值型(education-num 是 education 的数值化版本, 模型更容易处理)
    marital-status	婚姻状况	            类别型
    occupation	    职业	                类别型
    relationship	家庭角色（丈夫/妻子等) 类别型
    race            种族	                类别型
    sex	            性别	                类别型
    capital-gain	资本收益	            数值型
    capital-loss	资本损失	            数值型
    hours-per-week	每周工作时间	        数值型
    native-country	国家	                类别型

    income          是否年收入 > 50K      <=50K / >50K

    这些样本数据存在以下问题：
        存在缺失值
        各属性数据类型不统一
        数据集本身没有列名，需要手动添加
    随机森林算法在训练和预测时，要求输入数据必须是数值格式且无缺失值
'''
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score
import time

# =====================
# 1. 数据加载
# =====================
columns = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

train = pd.read_csv('./adult.data', names=columns, sep=',', skipinitialspace=True)
test = pd.read_csv('./adult.test', names=columns, sep=',', skiprows=1, skipinitialspace=True)

# 去掉测试集标签中的 '.'
test['income'] = test['income'].str.replace('.', '', regex=False)

# =====================
# 2. 数据清洗
# =====================
# 替换缺失值 '?'
train.replace('?', np.nan, inplace=True)
test.replace('?', np.nan, inplace=True)

# 删除缺失值，这里不选择填充，缺失值少，避免人为填充引入数据噪声
# 当数据缺失比例较高时，若直接删除样本会导致数据量大幅减少甚至影响数据分布
train.dropna(inplace=True)
test.dropna(inplace=True)

# 去掉测试集标签中的 '.'
test['income'] = test['income'].str.replace('.', '', regex=False)

# ===================================
# 3. 类别特征处理，最严谨的办法是 one-hot
# ===================================
# 类别型数据转换成数值型数据
le = LabelEncoder()

for col in train.columns:
    if train[col].dtype == 'object': # 判断是不是字符串 / 类别型
        train[col] = le.fit_transform(train[col])
        test[col] = le.transform(test[col])

# =====================
# 4. 特征工程（对数变换）
# =====================
train['capital-gain'] = np.log1p(train['capital-gain'])
train['capital-loss'] = np.log1p(train['capital-loss'])

test['capital-gain'] = np.log1p(test['capital-gain'])
test['capital-loss'] = np.log1p(test['capital-loss'])

# =====================
# 5. 数据划分
# =====================
X_train = train.drop('income', axis=1)
y_train = train['income']

X_test = test.drop('income', axis=1)
y_test = test['income']

# =====================
# 6. 模型训练与评估
# =====================
n_estimators_list = [2, 10, 50, 100, 200, 500]

accuracy_list = []
f1_list = []
time_list = []

for n in n_estimators_list:
    model = RandomForestClassifier(n_estimators=n, random_state=42)

    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    accuracy_list.append(acc)
    f1_list.append(f1)
    time_list.append(end - start)

    print(f"n_estimators={n} -> Accuracy: {acc:.4f}, F1: {f1:.4f}, Time: {end-start:.2f}s")

# =====================
# 7. 可视化
# =====================
plt.figure(figsize=(12, 5))

# 准确率 & F1
plt.subplot(1, 2, 1)
plt.plot(n_estimators_list, accuracy_list, marker='o', label='Accuracy')
plt.plot(n_estimators_list, f1_list, marker='o', label='F1 Score')
plt.xlabel('n_estimators')
plt.ylabel('Score')
plt.title('Model Performance')
plt.legend()

# 时间
plt.subplot(1, 2, 2)
plt.plot(n_estimators_list, time_list, marker='o', label='Training Time')
plt.xlabel('n_estimators')
plt.ylabel('Time (s)')
plt.title('Training Time')
plt.legend()

plt.tight_layout()
plt.show()
plt.savefig('./result.png', dpi=300)

'''
随着参数 n_estimators 的不断增大，随机森林算法预测结果的评估指标不断提升，但提升效果逐渐减弱。
当 n_estimators = 500 时，模型预测结果的评估指标最优，说明模型在该参数下达到了较好的效果。
结合准确率、F1 指数和模型训练时间三个因素进行考虑，在 n_estimators 的取值中，取值为 100 时模型的预测效果较好。

本实验数据量较小，随机森林参数的选择不会对模型性能产生特别大的影响，过多参数反而可能导致过拟合
'''
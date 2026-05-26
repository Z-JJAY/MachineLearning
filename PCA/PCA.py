'''
PCA 在癌症基因组图谱数据中的应用

利用 Sklearn 机器学习库中的 PCA 算法对该数据集特征进行降维，
利用 SVM 算法分别对降维前后的数据进行学习，
使用这两个 SVM 模型对同一个新数据集的癌症种类进行对比分析。

本次癌症基因组图谱数据集记录了 801 个样本数据，其特征数据由癌症患者的以下指标构成：
    RPPA（评估蛋白表达）
    DNA methylation（DNA 甲基化）
    Copy number（拷贝数变化，通过 SNP 阵列测量）
    Mutation（突变信息）
    microRNA（microRNA 表达）
其中每个指标包含多个数据，每个样本共有 20532 个属性。样本标签为癌症类型，数据集中共记录了 5 种癌症类型，分别用数字 1、2、3、4、5 表示。

由于癌症基因组图谱数据特征维度非常高，这对算法的训练和预测都造成了较大困难，因此对训练集和测试集的数据特征进行了 PCA 降维处理，然后分别对降维前后的数据进行训练和测试。
'''
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. 读取数据
data = pd.read_csv("./data.csv")
labels = pd.read_csv("./labels.csv")

# 2. 去掉无用的样本编号列
X = data.iloc[:, 1:].values
y = labels.iloc[:, 1].values

# 3. 标签编码
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 5. 标准化
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# 6. 不使用 PCA，直接训练 SVM
svm_original = SVC(kernel="linear", random_state=42) # 维度高，适合线性核，计算效率高
svm_original.fit(X_train_std, y_train)

y_pred_original = svm_original.predict(X_test_std)

print("===== 未使用 PCA 的 SVM 结果 =====")
print("准确率：", accuracy_score(y_test, y_pred_original))
print("分类报告：")
print(classification_report(y_test, y_pred_original, target_names=encoder.classes_))
print("混淆矩阵：")
print(confusion_matrix(y_test, y_pred_original))

# 7. 使用 PCA 降维
pca = PCA(n_components=7) # 0.95：保留 95 % 的信息(方差)
# 整数指定“保留多少维”，浮点数指定“保留多少信息”，维度由 PCA 自动决定
X_train_pca = pca.fit_transform(X_train_std)
X_test_pca = pca.transform(X_test_std)

print("\n===== PCA 信息 =====")
print("各主成分方差贡献率：", pca.explained_variance_ratio_)
print("累计方差贡献率：", np.sum(pca.explained_variance_ratio_))
# “方差 ≈ 信息量”，因为 变化越大的方向，包含区分数据的能力越强
# “方差大 ≠ 一定有用”，噪声也可能方差大，某些关键特征变化小但很重要
# 某些基因在不同癌症中变化很大 → 重要
# 某些基因几乎不变 → 可以丢掉
# PCA 就是在自动做这个筛选

# 8. 使用 PCA 后的数据训练 SVM
svm_pca = SVC(kernel="linear", random_state=42)
svm_pca.fit(X_train_pca, y_train)

y_pred_pca = svm_pca.predict(X_test_pca)

print("\n===== 使用 PCA 后的 SVM 结果 =====")
print("准确率：", accuracy_score(y_test, y_pred_pca))
print("分类报告：")
print(classification_report(y_test, y_pred_pca, target_names=encoder.classes_))
print("混淆矩阵：")
print(confusion_matrix(y_test, y_pred_pca))

# 9. 对比结果
print("\n===== 对比结果 =====")
print("未使用 PCA 准确率：", accuracy_score(y_test, y_pred_original))
print("使用 PCA 准确率：", accuracy_score(y_test, y_pred_pca))

'''
未使用 PCA 准确率： 0.991701244813278
使用 PCA 准确率(n_components=0.95)： 0.991701244813278
使用 PCA 准确率(n_components=0.8)： 0.991701244813278
使用 PCA 准确率(n_components=0.5)： 0.995850622406639

使用 PCA 准确率(n_components=5)： 0.9626556016597511
使用 PCA 准确率(n_components=7)： 0.983402489626556
使用 PCA 准确率(n_components=10)：0.991701244813278

'''
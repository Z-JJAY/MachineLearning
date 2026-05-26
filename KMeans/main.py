'''
KMeans: 将数据集按 8：2 的比例划分为训练集 + 测试集
        使用训练集分别训练 k = 3/5/7 时的 KMeans 算法模型
        得到训练集的簇中心
        将训练完成的算法模型对测试集进行聚类

        手动生成 3 批 数据，每批包含 300 个样本数据，
        每个样本数据有两个属性，每个属性的数据由不同均值、同一方差的高斯函数生成
        不同批样本数据间的属性数据均值差别较大
'''
class KMeans:
    def __init__(self, k, max_iter=20):
        """
        :param k: int 簇的数量
        :param max_iter: int 聚类的最大迭代次数
        """
        self._k = k
        self.max_iter = max_iter

    def init_centers(self, k, dataset):
        """
        初始化簇中心：
        选取数据集中的前 k 个样本数据作为簇中心

        :param k: int 簇的个数
        :param dataset: ndarray 数据集
        """
        self.center_dict = {}
        for i in range(k):
            self.center_dict[i] = dataset[i]

    def get_centers(self):
        """
        获取簇中心：
        主要用于外部实例化对象调用
        """
        return self.center_dict

    def calc_dist(self, simple1, simple2):
        """
        计算距离：
        该函数是计算两个点之间的欧式距离

        :param simple1: ndarray 第一个样本点的位置
        :param simple2: ndarray 第二个样本点的位置
        """
        return np.linalg.norm(simple1 - simple2)

    def fit(self, X):
        """
        模型拟合（模型训练）

        :param X: ndarray 样本数据
        """
        ds = copy.deepcopy(X)
        epoch = 0

        self.init_centers(self._k, ds)

        ds = np.insert(ds, 2, values=-1, axis=1)
        total_last = np.inf

        while epoch <= self.max_iter:
            cluster_dist = {i: 0 for i in range(self._k)}

            for simple in ds:
                min_dist = np.inf
                min_label = -1

                for label in self.center_dict.keys():
                    dist = self.calc_dist(simple[:2], self.center_dict[label])

                    if dist < min_dist:
                        min_dist = dist
                        min_label = label

                simple[2] = min_label
                cluster_dist[int(min_label)] = cluster_dist[int(min_label)] + min_dist

            loss_now = sum(cluster_dist.values())

            if total_last == loss_now:
                break

            total_last = loss_now

            for label in self.center_dict.keys():
                simple_list = ds[ds[:, 2] == label]

                x = np.mean(simple_list[:, 0])
                y = np.mean(simple_list[:, 1])

                self.center_dict[label] = [x, y]

            epoch += 1

    def predict(self, arr_data):
        """
        模型预测

        :param arr_data: ndarray 样本数据
        """
        ret_lst_label = []

        for sample in arr_data:
            lst_d = []

            for key in self.center_dict:
                d = self.calc_dist(sample, self.center_dict[key])
                lst_d.append(d)

            index_min = np.argmin(lst_d)
            label = list(self.center_dict.keys())[index_min]
            ret_lst_label.append(label)

        return ret_lst_label

import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --------------------
#       数据准备
# --------------------
iris = load_iris()

X = iris.data # 特征， 4 维 (150, 4)
y = iris.target # 标签, 3 类 (150, 1)

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------
#       模型训练
# --------------------
kmeans = KMeans(
    n_clusters=3,      # 聚类簇数
    random_state=42,   # 固定随机种子，保证结果可复现
    n_init=10          # 初始化中心点的次数
)

cluster_labels = kmeans.fit_predict(X_scaled)

# ---------------------
#       打印结果
# ---------------------
print("聚类中心：")
print(kmeans.cluster_centers_)

print("\n聚类结果标签：")
print(cluster_labels)

# ---------------------
#  PCA 降到 2 维, 可视化
# ---------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

centers_pca = pca.transform(kmeans.cluster_centers_)

# ---------------------
#       绘制聚类结果
# ---------------------
plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=cluster_labels,
    cmap="viridis",
    s=50,
    label="Samples"
)

# 绘制聚类中心
plt.scatter(
    centers_pca[:, 0],
    centers_pca[:, 1],
    c="red",
    marker="X",
    s=200,
    label="Cluster Centers"
)

plt.title("K-means Clustering on Iris Dataset")
plt.xlabel("PCA Feature 1")
plt.ylabel("PCA Feature 2")
plt.legend()
plt.show()
plt.savefig("kmeans.png")



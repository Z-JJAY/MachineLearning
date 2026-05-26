import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:

    def __init__(self, n_iteration=3000, learning_rate=0.005, gradient=True):
        '''
        :param n_iteration: 梯度下降的轮数
        :param learning_rate: 梯度下降学习率
        :param gradient: 是否采用梯度下降法(T)或正规方程法(F)，如果使用正则化，只支持梯度下降
        '''

        self.n_iteration = n_iteration
        self.learning_rate = learning_rate
        self.gradient = gradient

    def initialize_weights(self, n_features):
        '''
        初始化线性模型的参数
        :param n_features: 训练样本的特征数量
        '''
        limit = np.sqrt(1 / n_features) # 控制随机初始化的范围，避免权重太大或者太小，特征越多，权重应该越小
        w = np.random.uniform(-limit, limit, (n_features, 1)) # 生成列向量
        b = 0
        self.w = np.insert(w, 0, b, axis=0) # 把 b 插到 w 最前面

    def fit(self, X, y):
        '''
        模型训练
        :param X:  样本特征数据
        :param y:  样本标签数据
        '''
        m_samples, n_features = X.shape # 样本数量和特征数量
        self.initialize_weights(n_features) # 初始化权重
        X = np.insert(X, 0, 1, axis=1) # 给 X 加一列 1 - 对应偏置
        y = np.reshape(y, (m_samples,1)) # y 变为列向量
        if self.gradient: # 梯度下降法
            self.loss_ = []
            self.index = []
            for i in range(self.n_iteration):
                y_pred = X.dot(self.w)  #预测值
                w_grad = X.T.dot(y - y_pred) / m_samples    # 梯度
                self.w = self.w + self.learning_rate * w_grad   # 更新权重
        else:  # 正规方程闭式解
            X = np.matrix(X)
            y = np.matrix(y)
            X_T_X = X.T.dot(X)
            self.w = X_T_X.I.dot(X.T).dot(y)

    def predict(self, x):
        '''
        模型预测
        :param x: 样本特征数据
        '''
        x = np.insert(x, 0, 1, axis=1)
        y_pred = np.dot(x, self.w)
        return y_pred

from sklearn.datasets import load_diabetes
'''
    糖尿病数据集
        442 个样本数据
        10 个特征：年龄、性别、体质指数、血压、s1-s6(六种血清化验数据)
                  每一列都做了均值中心化处理、用标准差乘以个体数量调整了数值范围
        label: 一年后疾病进展的定量测量(值是 25-346 的整数)
'''
# 数据准备
X, y = load_diabetes(return_X_y=True) # 获取样本特征数据和样本标签数据

index_split = int(X.shape[0] * 0.8) # 获取数据集在 80% 处的样本索引
# 8：2 的比例划分训练集和测试集
train_X = X[:index_split]
train_y = y[:index_split]
test_X = X[index_split:]
test_y = y[index_split:]

# 调用
mode = LinearRegression(n_iteration=50000, learning_rate=0.1, gradient=True)
mode1 = LinearRegression(gradient=False)

# 训练
mode.fit(train_X, train_y)
mode1.fit(train_X, train_y)

# 预测
pred = mode.predict(test_X).reshape(1,-1)[0] # 整理为一行 [[3.2],[4.5],[2.8]] -> [[3.2, 4.5, 2.8]] -> [3.2, 4.5, 2.8]
pred1 = mode1.predict(test_X).reshape(1,-1)[0]

# 评估
index = test_y.argsort(axis=0) # 得到 test_y 从小到大排序时对应的索引
label = test_y[index].tolist() # 真实值变成从小到大排序
GD_pred = pred[index] # 按照同样的索引重排梯度下降模型的预测值
OLR_pred = pred1.A[0][index] # .A 转成普通 array 取出第一行变成一维预测数组

# 可视化
plt.figure(figsize=(20, 8))  # 定义画布大小
plt.subplot(121)  # 1 行 2 列，第 1 个子图

plt.plot(range(len(label)), label, label='label') # 真实值
plt.plot(range(len(label)), OLR_pred, label='OLR_pred') # 正规方程预测值
plt.title('OLR predict result')   # 标题
plt.xlabel('samples number')      # x轴
plt.ylabel('label_value')         # y轴
plt.legend()  # 显示图例

plt.subplot(122)
plt.plot(range(len(label)), label, label='label')
plt.plot(range(len(label)), GD_pred, label='GD_pred')
plt.title('GD predict result')
plt.xlabel('samples number')
plt.ylabel('label_value')
plt.legend()

plt.savefig('linear_regression_result.png', dpi=300, bbox_inches='tight')
plt.show()
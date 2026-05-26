import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 数据
X, y = load_diabetes(return_X_y=True)

# 划分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 评估
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# ================== 画图 ==================

plt.figure(figsize=(12,5))

# -------- 图1：真实 vs 预测（散点图）--------
plt.subplot(121)
plt.scatter(y_test, y_pred, alpha=0.7)

# 理想对角线
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--')

plt.xlabel("True value")
plt.ylabel("Predicted value")
plt.title("OLS: True vs Pred")

# -------- 图2：排序后的对比曲线 --------
index = y_test.argsort()

plt.subplot(122)
plt.plot(y_test[index], label='True')
plt.plot(y_pred[index], label='Pred')

plt.xlabel("Samples (sorted)")
plt.ylabel("Value")
plt.title("OLS Prediction Curve")
plt.legend()

plt.tight_layout()
plt.show()
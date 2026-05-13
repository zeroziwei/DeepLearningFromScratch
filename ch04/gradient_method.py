# coding: utf-8
import numpy as np
import matplotlib.pylab as plt
from gradient_2d import numerical_gradient


def gradient_descent(f, init_x, lr=0.01, step_num=100):
    x = init_x
    x_history = []

    for i in range(step_num):
        # x.copy()：复制 x 数组，避免直接修改原始数据。
        x_history.append(x.copy())
        # numerical_gradient(f, x)：计算函数 f 在 x 处的梯度。
        grad = numerical_gradient(f, x)
        # x -= lr * grad：更新 x，按照梯度方向和学习率调整位置。
        x -= lr * grad
    # np.array(x_history)：把 x_history 列表转换成 numpy 数组，方便后续使用。

    return x, np.array(x_history)


def function_2(x):
    # x[0] ** 2 + x[1] ** 2：计算 x 数组里每个元素的平方，再加起来。
    return x[0] ** 2 + x[1] ** 2


init_x = np.array([-3.0, 4.0])

lr = 0.1  # 学习率
step_num = 20  # 迭代次数
x, x_history = gradient_descent(function_2, init_x, lr=lr, step_num=step_num)

plt.plot([-5, 5], [0, 0], "--b")  # 画 x 轴
plt.plot([0, 0], [-5, 5], "--b")  # 画 y 轴
plt.plot(x_history[:, 0], x_history[:, 1], "o")
# 画 x 轴范围
plt.xlim(-3.5, 3.5)
plt.ylim(-4.5, 4.5)
plt.xlabel("X0")
plt.ylabel("X1")
plt.show()

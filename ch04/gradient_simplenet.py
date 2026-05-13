# coding: utf-8
import sys, os

sys.path.append(os.pardir)  # 为了导入父目录中的文件而进行的设定
import numpy as np
from common.functions import softmax, cross_entropy_error
from common.gradient import numerical_gradient


class simpleNet:
    def __init__(self):
        self.W = np.random.randn(2, 3)

    def predict(self, x):
        # np.dot(x, self.W)：计算 x 和 W 的点积，得到 z。
        return np.dot(x, self.W)

    def loss(self, x, t):
        z = self.predict(x)
        # softmax(z)：计算 z 的 softmax 值，得到 y。
        y = softmax(z)
        # cross_entropy_error(y, t)：计算 y 和 t 的交叉熵误差，得到 loss。
        loss = cross_entropy_error(y, t)

        return loss


x = np.array([0.6, 0.9])
# 定义输入数据 x，是一个 2 维数组，表示 2 个特征。
t = np.array([0, 0, 1])
# 定义目标数据 t，是一个 3 维数组，表示 3 个类别。
# 这里 t 是 one-hot 编码，表示第 3 个类别是正确的。
# [0, 0, 1] 表示第 3 个类别是正确的，其他两个类别是错误的。
net = simpleNet()

f = lambda w: net.loss(x, t)  # 定义一个匿名函数，计算 net.loss(x, t)。
dW = numerical_gradient(f, net.W)

print(dW)

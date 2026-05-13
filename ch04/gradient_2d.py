# coding: utf-8
# cf.http://d.hatena.ne.jp/white_wheels/20100327/p3
import numpy as np
import matplotlib.pylab as plt
from mpl_toolkits.mplot3d import Axes3D


def _numerical_gradient_no_batch(f, x):
    # 你只知道「站在这儿有多高」，没有求导公式时，可以非常非常小地挪一下脚：
    # 先往第 1 个方向挪一点点，再往反方向挪一点点，看高度差，
    # 就能估出「往这个方向坡有多陡」。
    # 两个方向各做一遍，就得到两个「坡陡不陡」的数字，合起来就是梯度。
    h = 1e-4  # 0.0001
    # np.zeros_like(x)：新建一个和 x 形状、类型相同 的数组，
    # 元素先全是 0，用来装每个分量算出来的偏导数。
    grad = np.zeros_like(x)
    # x.size：x 数组里有多少个元素。
    for idx in range(x.size):
        tmp_val = x[idx]
        # 先往第 1 个方向挪一点点，再往反方向挪一点点，看高度差，
        # 就能估出「往这个方向坡有多陡」。
        x[idx] = float(tmp_val) + h
        # 先往第 1 个方向挪一点点，再往反方向挪一点点，看高度差，
        # 就能估出「往这个方向坡有多陡」。
        fxh1 = f(x)  # f(x+h)

        x[idx] = tmp_val - h
        # 先往第 1 个方向挪一点点，再往反方向挪一点点，看高度差，
        # 就能估出「往这个方向坡有多陡」。
        fxh2 = f(x)  # f(x-h)
        # 中心差分法：用 f(x+h) 和 f(x-h) 的差，除以 2h，得到近似导数。
        grad[idx] = (fxh1 - fxh2) / (2 * h)
        # 还原值，让 x 保持原样，以便下次计算。
        x[idx] = tmp_val  # 还原值

    return grad


def numerical_gradient(f, X):
    # X.ndim == 1：X 是 1 维数组（就是只有一个方向）。
    if X.ndim == 1:
        return _numerical_gradient_no_batch(f, X)
    else:
        # np.zeros_like(X)：新建一个和 X 形状、类型相同 的数组，
        # 元素先全是 0，用来装每个分量算出来的梯度。
        grad = np.zeros_like(X)

        # enumerate(X)：遍历 X 数组，每次拿到一个元素 x 和它的索引 idx。
        for idx, x in enumerate(X):
            # 对每个元素 x，都调用 _numerical_gradient_no_batch 来算梯度。
            grad[idx] = _numerical_gradient_no_batch(f, x)

        return grad


def function_2(x):
    if x.ndim == 1:
        # np.sum(x**2)：把 x 数组里每个元素都平方，再加起来。
        return np.sum(x**2)
    else:
        return np.sum(x**2, axis=1)


def tangent_line(f, x):
    d = numerical_gradient(f, x)
    print(d)
    y = f(x) - d * x
    return lambda t: d * t + y


if __name__ == "__main__":
    x0 = np.arange(-2, 2.5, 0.25)
    # print("x0:", x0)
    x1 = np.arange(-2, 2.5, 0.25)
    # print("x1:", x1)
    # np.meshgrid(x0, x1)：生成两个网格点矩阵 X 和 Y，
    # 每个矩阵都是二维的，每个元素对应一个 (x0, x1) 组合。
    X, Y = np.meshgrid(x0, x1)
    # 打印 X 和 Y 的形状，应该是 (18, 18)。
    print("X:", X.shape)
    print("Y:", Y.shape)
    # X.flatten()：把 X 矩阵变成一维数组。
    X = X.flatten()
    # Y.flatten()：把 Y 矩阵变成一维数组。
    Y = Y.flatten()
    print("X:", X.shape)
    print("Y:", Y.shape)
    # np.array([X, Y]).T：把 X 和 Y 数组堆成两列，变成一个 2 行 N 列的矩阵。
    print("np.array([X, Y]).T:", np.array([X, Y]).T.shape)
    grad = numerical_gradient(function_2, np.array([X, Y]).T)
    # 打印梯度，应该是 2 行 N 列的矩阵。
    print("grad:", grad.shape)
    plt.figure()
    # plt.quiver(X, Y, -grad[:, 0], -grad[:, 1], angles="xy", color="#666666")：
    # 画箭头图，X 和 Y 是箭头起点，-grad[:, 0] 和 -grad[:, 1] 是箭头长度和方向。
    # angles="xy"：让箭头方向用 x 和 y 坐标表示。
    # color="#666666"：箭头颜色是灰的。
    plt.quiver(
        X, Y, -grad[:, 0], -grad[:, 1], angles="xy", color="#666666"
    )  # ,headwidth=10,scale=40,color="#444444")
    plt.xlim([-2, 2])
    plt.ylim([-2, 2])
    plt.xlabel("x0")
    plt.ylabel("x1")
    plt.grid()
    plt.draw()
    plt.show()

"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.

    region_style = dict(levels=[-.5, .5, 1.5, 2.5], alpha=.45)
    
    point_style = dict(s=25, edgecolors="white", vmin=0, vmax=2)

    ax.contourf(xx, yy, region, **region_style)
    # 在当前坐标系（ax）上，画出带有填充颜色的等高线图（也可以理解为平滑的色块图）。
    # xx, yy：X轴和Y轴的网格坐标点矩阵。
    # region：对应每个坐标点的类别标签矩阵（里面全是0、1、2）。
    # **region_style：字典解包，把刚才定义的 levels 和 alpha 参数塞进去。

    ax.scatter(X[:, 0], X[:, 1], c=y, **point_style)
    # 画散点图。X[:, 0]和X[:, 1]是花瓣长宽，c=y表示直接按照真实标签上色，并应用刚刚定义的点样式。

    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)")
    # 设置坐标轴标签。 (cm)")
    


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.

    for k, ax in enumerate(axes):
    # 遍历 3 个子图，k 分别是 0, 1, 2，代表三个类别。
    
        im = ax.contourf(xx, yy, probabilities[..., k], levels=np.linspace(0, 1, 11))
    # 画填充等高线图。
    # probabilities[..., k] 切片：取三维矩阵的最后一维的第 k 个，得到形状为 (120, 160) 的二维概率矩阵。
    # levels=np.linspace(0, 1, 11)：把概率值从 0 到 1 等分成 10 个区间（11个边界值），每个区间对应一档颜色。
    
        ax.set(title=class_names[k], xlabel="Petal length (cm)")
    # 设置子图标题为对应的花名，并设置 X 轴标签。

    axes[0].set_ylabel("Petal width (cm)")
    # 只在最左边的第一个子图设置 Y 轴标签。

    fig = axes[1].figure

    fig.colorbar(im, ax=axes, label="Probability")
    # 给整张画布右侧添加一个共享的颜色条，表示概率从 0 到 1 的变化。



# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    
    # 提取模型学习参数：
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 生成3x3网格，绘制分类平面：
    x2_grid, x3_grid = np.meshgrid([2.5, 3.0, 3.5],[4.4, 4.9, 5.35],)    
    x4_grid = -(w2*x2_grid + w3*x3_grid + b) / w4
    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="gray", alpha=0.3)

    class_names = {1: "versicolor", 2: "virginica"}
    colors = ["#C26010", "#007B58"]   

    # 按真实标签分别画出两种花。类别 1 是 versicolor，类别 2 是 virginica。
    for class_id, color in zip((1,2), colors):
     
        observed = X[y == class_id]
        # 提取每个特征下的观测点

        ax.scatter(*observed.T,color=color,
                   edgecolors="black",s=19,label=class_names[class_id])
        # 机器学习吐出来的是每行一个样本，每列一个特征
        # scatter要的是三个参数：所有点的横坐标、所有点的纵坐标、所有点的竖坐标。
        # * 把这三行拆成三个位置参数。

    ax.set(
        title="Decision boundary: P(virginica) = 0.5",
        xlabel="Sepal width (cm)",
        ylabel="Petal length (cm)",
        zlabel="Petal width (cm)",
        )
    # 设置子图的标题和三个坐标轴的标签。

    ax.view_init(elev=22, azim=-60)
    # 调整 3D 视角（仰角 22 度，方位角 -60 度）。

    ax.legend(loc="upper left")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    
    grid = np.meshgrid(np.linspace(2.0, 3.8, 11), np.linspace(3.0, 7.0, 15),
                   np.linspace(1.0, 2.5, 11), indexing="ij")
    # 在三个特征的真实范围内均匀切分，生成形状为 (11, 15, 11) 的密集三维网格坐标。
    # 参数1：np.linspace(2.0, 3.8, 11) -> 在特征1（花萼宽）范围，切出 11 个点。
    # 参数2：np.linspace(3.0, 7.0, 15) -> 在特征2（花瓣长）范围，切出 15 个点。
    # 参数3：np.linspace(1.0, 2.5, 11) -> 在特征3（花瓣宽）范围，切出 11 个点。
    # 参数4：indexing="ij" -> 告诉 NumPy 按矩阵行(i)和列(j)的顺序生成。
    # 如果删掉 "ij"：NumPy 会按 "xy" 模式去瞎排，（默认情况 indexing="xy"（二维常用）:行数跟着 Y 走，列数跟着 X 走。这符合我们平时画平面直角坐标系（X横、Y竖）的习惯。）
    #         将把第二维（长度为15的那个）强行换到前面，生成的形状会变成奇怪的 (15, 11, 11)。


    probes = np.column_stack([coordinate.ravel() for coordinate in grid])
    # 将三维网格拉平，拼接成形状为 (1815, 3) 的二维矩阵，作为模型预测的输入。
    
    p = model.predict_proba(probes)
    # 预测这 1815 个空间点属于两个类别的概率。
    # 返回（1815，2）
    
    p_virginica = p[:, 1]
    # 这里选择画 2 的探针；若要画 1（versicolor）的探针就改成p[:,0]
    # 提取属于类别 2（Virginica）的概率值，用于后续颜色映射。
    
    im = ax.scatter(*probes.T, c=p_virginica, vmin=0, vmax=1,
                        cmap="viridis", s=6, alpha=0.45)
    # 画探针：每个点的位置来自 probes，颜色来自该点的预测概率。
    # 在第 2 和第 3 个子图中绘制 1815 个概率散点，颜色深浅代表概率大小。

    class_names = {1: "versicolor", 2: "virginica"}
    colors = ["#C26010", "#007B58"]

    for class_id, color in zip((1, 2), colors):
        observed = X[y == class_id]
        ax.scatter(*observed.T,color=color,
            edgecolors="black",s=19,label=class_names[class_id])

    ax.set(title="3D probability",
           xlabel="Sepal width (cm)",
           ylabel="Petal length (cm)",
           zlabel="Petal width (cm)",
           )

    ax.view_init(elev=22, azim=-60)

    ax.legend(loc="upper left")

    fig = ax.figure
    ax.set_position([0.06, 0.10, 0.72, 0.80])
    # 三维图占左侧，右侧给竖轴标题和色条留空间。

    cax = fig.add_axes([0.86, 0.25, 0.018, 0.50])
    # 色条位置单独指定。0.86 是它的左边在整张画布上的位置。

    bar = fig.colorbar(
        im,
        cax=cax,
        ticks=[0, 0.25, 0.5, 0.75, 1],
        label="P(virginica)",
    )
    bar.solids.set_alpha(1)
    # 点云保持半透明，色条本身用实色，方便读数。

    
# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    W, b = state
    # 取出当前轮次保存的权重和偏置。

    grid_raw, grid_scaled = grid
    # 原始厘米网格用于画图，标准化网格用于计算模型分数。

    scores = grid_scaled @ W + b
    region = scores.argmax(axis=1).reshape(shape)
    # 每个探针取分数最高的类别，再还原成二维分类区域。

    xx = grid_raw[:, 0].reshape(shape)
    yy = grid_raw[:, 1].reshape(shape)
    # 把探针的两列坐标还原成绘图网格。

    ax.clear()
    plot_regions(ax, xx, yy, region, X, y)
    # 清掉上一帧，复用 Task 1 的分类区域绘图函数。
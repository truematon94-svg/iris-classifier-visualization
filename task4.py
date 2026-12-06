from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from tasks import draw_frame, plot_probability_3d


def save_learning_animation(out, grid, shape, scaler, X, y):
    data_dir = Path(__file__).resolve().parent / "data"

    with np.load(data_dir / "learning_states.npz") as saved:
        weights = saved["weights"]
        biases = saved["biases"]
    # 读取已经保存的训练参数。

    history = np.genfromtxt(
        data_dir / "learning_history.csv",
        delimiter=",",
        names=True,
    )
    # 读取每轮的训练和验证准确率，用于动画标题。

    frame_grid = (grid, scaler.transform(grid))
    # 复用 main.py 的原始网格和训练集标准化器，只转换一次网格。

    epochs = range(len(weights))
    # 按顺序播放第 0 到第 300 轮，每轮一帧。

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")

    def update(epoch):
        state = (weights[epoch], biases[epoch])
        draw_frame(ax, state, frame_grid, shape, X, y)
        # 调用 tasks.py 中的模板函数画当前轮次。

        train_accuracy = history["train_accuracy"][epoch]
        val_accuracy = history["val_accuracy"][epoch]
        ax.set_title(
            f"Epoch {epoch} | Train: {train_accuracy:.1%} | "
            f"Validation: {val_accuracy:.1%}"
        )
        # 更新这一帧的轮次和准确率。

    animation = FuncAnimation(fig, update, frames=epochs)
    animation.save(out / "task4_learning.gif", writer=PillowWriter(fps=20))
    plt.close(fig)


def save_boundary_overlay(out, model, X, y):
    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2_grid, x3_grid = np.meshgrid([2.8, 3.0, 3.2], [4.5, 5.0, 5.5])
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    # 沿用 Task 2 的公式，求 P(virginica) = 0.5 的平面。

    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="gray", alpha=0.3)
    plot_probability_3d(ax, model, X, y)
    # 在同一个 ax 上画平面，再复用 Task 3 的探针、实测点和色条。

    ax.set_title("3D probability with the P(virginica) = 0.5 plane")
    fig.savefig(out / "task4_boundary_overlay.png", dpi=160)
    plt.close(fig)
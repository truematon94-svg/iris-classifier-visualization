# Iris 分类可视化

深圳大学《Python 程序设计》项目二。用 Matplotlib 展示 Iris 分类器的二维决策区域、三类预测概率及三维二分类边界，并回放模型的训练状态。

## 运行

在仓库根目录执行：

~~~bash
python -m pip install -r requirements.txt
python main.py --completed
~~~

默认将图片与 GIF 保存到 [outputs/](outputs/)。`--completed` 会检查必做的绘图调用是否还有未实现项。若要把本次结果写到另一个目录，可运行：

~~~bash
python main.py --completed --out outputs-reproduced
~~~

## 实验与结果

二维实验用花瓣长和花瓣宽比较逻辑回归与随机森林。Iris 的 150 朵花按物种分层划为 105 朵训练、45 朵验证，随机种子为 42。标准化器在训练集上拟合，验证样本和绘图探针使用同一变换。

| 模型 | 验证集正确数 | 准确率 |
| --- | ---: | ---: |
| 逻辑回归 | 41 / 45 | 91.1% |
| 随机森林 | 43 / 45 | 95.6% |

三维实验使用变色鸢尾（versicolor）和维吉尼亚鸢尾（virginica）的 100 条样本拟合二分类逻辑回归。三轴依次为萼片宽、花瓣长和花瓣宽，单位为厘米。灰色平面为 `P(virginica) = 0.5`，概率云使用统一的 0–1 色标。

| 任务 | 输出 |
| --- | --- |
| 1 · 二维分类区域 | [逻辑回归](outputs/logistic_regions.png)、[随机森林](outputs/forest_regions.png) |
| 1 · 二维物种概率 | [逻辑回归](outputs/logistic_probabilities.png)、[随机森林](outputs/forest_probabilities.png) |
| 2 · 三维决策平面 | [boundary_3d.png](outputs/boundary_3d.png) |
| 3 · 三维概率云 | [probability_3d.png](outputs/probability_3d.png) |
| 4 · 三维叠加 | [task4_boundary_overlay.png](outputs/task4_boundary_overlay.png)，在同一坐标系中显示概率探针、实测花朵和决策平面 |
| 4 · 训练回放 | [task4_learning.gif](outputs/task4_learning.gif)，第 0–300 轮各一帧，20 帧/秒 |

训练回放使用随仓库提供的 [学习状态](data/learning_states.npz) 和 [准确率历史](data/learning_history.csv)。各帧使用同一组花朵和探针坐标，按当前轮次的权重与偏置更新分类背景。生成 GIF 所需时间通常比静态图长，程序结束后可以在输出目录看到两个扩展结果。

## 文件分工

- [main.py](main.py) 加载数据、拟合模型并调度所有图的输出。
- [tasks.py](tasks.py) 绘制二维区域、概率图、三维视图和动画单帧。
- [task4.py](task4.py) 保存三维叠加图和训练回放动画。


# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.datasets import load_iris


def train_and_visualize_decision_tree():
    """训练决策树并可视化模型结构"""
    # 1. 加载数据集
    iris = load_iris()
    X = iris.data  # 特征矩阵 (花瓣长度、花瓣宽度、花萼长度、花萼宽度)
    y = iris.target  # 目标标签 (0:山鸢尾, 1:变色鸢尾, 2:维吉尼亚鸢尾)
    feature_names = iris.feature_names  # 特征名称
    class_names = list(iris.target_names)  # 类别名称

    # 2. 初始化决策树模型
    # max_depth: 树的最大深度，控制过拟合
    # min_samples_leaf: 叶节点所需的最小样本数，防止过拟合
    clf = tree.DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=30,
        random_state=123  # 添加随机种子，保证结果可复现
    )

    # 3. 训练模型
    clf.fit(X, y)

    # 4. 可视化决策树
    # 设置图像大小和分辨率
    plt.figure(figsize=(9, 6), dpi=100)

    # 绘制决策树，添加特征名称和类别名称提高可读性
    tree.plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,  # 节点填充颜色
        rounded=True,  # 节点边框圆角
        proportion=True,  # 显示样本比例而非数量
        precision=2  # 数值精度保留2位小数
    )

    plt.title("鸢尾花数据集决策树分类模型", fontproperties="SimHei", fontsize=15)
    plt.tight_layout()  # 自动调整布局，防止标签重叠
    plt.show()
    plt.savefig('iris_default_plot_dt.png')


if __name__ == "__main__":
    train_and_visualize_decision_tree()

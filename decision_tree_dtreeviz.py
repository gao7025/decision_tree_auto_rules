# -*- coding: utf-8 -*-
"""
决策树可视化示例：基于鸢尾花数据集
功能：训练决策树模型并使用dtreeviz进行可视化，包括完整树结构和特定样本的预测路径
"""

# 导入必要的库
import warnings
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
import dtreeviz


def load_iris_dataset():
    """加载鸢尾花数据集并返回特征、目标值和特征名称"""
    iris = datasets.load_iris()
    X = iris.data  # 特征矩阵
    y = iris.target  # 目标变量（类别标签）
    feature_names = iris.feature_names  # 特征名称
    class_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}  # 类别名称映射
    return X, y, feature_names, class_names


def train_decision_tree(X, y, max_depth=6, min_samples_leaf=20):
    """
    训练决策树模型

    参数:
        X: 特征矩阵
        y: 目标变量
        max_depth: 树的最大深度，控制过拟合
        min_samples_leaf: 叶节点的最小样本数，控制过拟合

    返回:
        训练好的决策树模型
    """
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=123  # 添加随机种子，保证结果可复现
    )
    clf.fit(X, y)
    return clf


def visualize_tree(model, X, y, feature_names, class_names, test_sample=None):
    """
    可视化决策树及预测路径

    参数:
        model: 训练好的决策树模型
        X: 训练特征
        y: 训练目标
        feature_names: 特征名称列表
        class_names: 类别名称映射字典
        test_sample: 待可视化路径的测试样本（可选）
    """
    # 忽略可视化过程中的警告信息
    warnings.filterwarnings("ignore")

    # 创建可视化模型
    viz_model = dtreeviz.model(
        model,
        X_train=X,
        y_train=y,
        target_name='label',
        feature_names=feature_names,
        class_names=class_names
    )

    # 可视化完整决策树
    print("正在显示完整决策树...")
    full_tree_viz = viz_model.view()
    full_tree_viz.show()
    # 可选：保存可视化结果
    full_tree_viz.save("full_tree_viz.svg")

    # 若提供测试样本，可视化其预测路径，会同步显示预测的路径
    if test_sample is not None:
        print("正在显示测试样本的预测路径...")
        sample_path_viz = viz_model.view(
            x=test_sample,
            show_just_path=False,  # 显示完整路径及分支
            orientation="TD"  # 上下方向布局 ，LR左右结构 。fancy=False 简洁模式
        )
        sample_path_viz.show()
        # 可选：保存路径可视化结果
        sample_path_viz.save("sample_path_viz.svg")


if __name__ == "__main__":
    # 1. 加载数据
    X_, y_, feature_names_, class_names_ = load_iris_dataset()

    # 2. 训练模型
    clf = train_decision_tree(X_, y_)

    # 3. 选择测试样本（第8个样本，索引为7）
    test_sample_ = X_[7]

    # 4. 可视化
    visualize_tree(clf, X_, y_, feature_names_, class_names_, test_sample_)

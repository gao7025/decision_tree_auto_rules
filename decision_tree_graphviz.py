# -*- coding: utf-8 -*-
# 导入必要的库（按标准库→第三方库顺序组织）
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.tree import export_graphviz
import graphviz


def train_iris_decision_tree():
    """
    训练鸢尾花数据集的决策树模型并可视化

    步骤包括：加载数据、定义模型、训练模型、可视化决策树
    """
    # 1. 加载鸢尾花数据集
    iris = load_iris()
    X = iris.data  # 特征数据（4个特征：花萼长度、花萼宽度、花瓣长度、花瓣宽度）
    y = iris.target  # 目标标签（3个类别：setosa, versicolor, virginica）
    feature_names = iris.feature_names  # 特征名称
    class_names = ['setosa', 'versicolor', 'virginica']  # 类别名称（与标签顺序对应）

    # 打印数据集基本信息（辅助理解数据）
    print(f"数据集基本信息：")
    print(f"特征名称：{feature_names}")
    print(f"样本数量：{X.shape[0]}")
    print(f"类别数量：{len(class_names)}\n")

    # 2. 定义决策树模型（参数说明）
    # max_depth=3：限制树的最大深度为3，防止过拟合
    # min_samples_leaf=50：叶子节点最少样本数为50，控制树的复杂度（鸢尾花共150样本，此参数使树更简洁）
    dt_clf = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=30,
        random_state=123  # 固定随机种子，保证结果可复现
    )

    # 3. 训练模型
    dt_clf.fit(X, y)
    print("模型训练完成！\n")

    # 4. 可视化决策树
    # 生成dot格式数据（决策树结构）
    dot_data = export_graphviz(
        dt_clf,
        out_file=None,  # 不输出文件，直接返回字符串
        feature_names=feature_names,  # 特征名称
        class_names=class_names,  # 类别名称
        filled=True,  # 按类别填充节点颜色
        rounded=True,  # 节点边框圆角
        special_characters=True  # 支持特殊字符
    )

    # 生成图形对象
    graph = graphviz.Source(dot_data)
    # print("决策树可视化完成，可通过graph.view()查看或graph.render()保存")

    return graph


if __name__ == "__main__":
    # 执行主函数
    tree_graph = train_iris_decision_tree()

    # 可选操作：显示图形（会自动调用默认浏览器打开）
    # tree_graph.view(filename='iris_graphviz_decision_tree')

    # 可选操作：保存为图片（需要安装graphviz软件）
    tree_graph.render('iris_graphviz_decision_tree', format='png', cleanup=True)

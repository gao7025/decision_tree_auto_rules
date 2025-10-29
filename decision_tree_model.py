# -*- coding: utf-8 -*-
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.metrics import classification_report
from typing import Tuple, List, Any, Optional
import graphviz
from sklearn.tree import export_graphviz


class IrisDecisionTree:
    """鸢尾花数据集决策树分类模型

    用于加载鸢尾花数据集、训练决策树模型、评估模型性能及可视化决策树
    """

    def __init__(self,
                 test_size: float = 0.3,
                 random_state: int = 123,
                 criterion: str = 'gini'):
        """初始化模型参数

        Args:
            test_size: 测试集占比，默认0.3
            random_state: 随机种子，保证结果可复现，默认123
            criterion: 决策树分裂标准，'gini'或'entropy'，默认'gini'
        """
        self.test_size = test_size
        self.random_state = random_state
        self.criterion = criterion
        self.model: Optional[DecisionTreeClassifier] = None  # 模型实例
        self.feature_names: List[str] = []  # 特征名称
        self.class_names: List[str] = ['setosa', 'versicolor', 'virginica']  # 类别名称

    def load_and_split_data(self) -> Tuple[Any, Any, Any, Any]:
        """加载鸢尾花数据集并划分训练集和测试集

        Returns:
            训练特征、测试特征、训练标签、测试标签的元组
        """
        iris = datasets.load_iris()
        self.feature_names = iris.feature_names
        x, y = iris.data, iris.target

        # 划分数据集
        x_train, x_test, y_train, y_test = train_test_split(
            x, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y  # 保持分层抽样，确保类别比例一致
        )
        return x_train, x_test, y_train, y_test

    def train_model(self, x_train: Any, y_train: Any) -> None:
        """训练决策树模型

        Args:
            x_train: 训练特征
            y_train: 训练标签
        """
        self.model = DecisionTreeClassifier(
            criterion=self.criterion,
            random_state=self.random_state
        )
        self.model.fit(x_train, y_train)

    def evaluate_model(self, x: Any, y: Any, dataset_name: str = "数据集") -> float:
        """评估模型在指定数据集上的性能

        Args:
            x: 特征数据
            y: 标签数据
            dataset_name: 数据集名称，用于输出标识

        Returns:
            模型准确率
        """
        if not self.model:
            raise ValueError("模型尚未训练，请先调用train_model方法")

        y_pred = self.model.predict(x)
        accuracy = metrics.accuracy_score(y, y_pred)

        print(f"\n{dataset_name}评估结果:")
        print(f"准确率: {accuracy:.4f}")
        print("混淆矩阵:\n", metrics.confusion_matrix(y, y_pred))
        print("分类报告:\n", classification_report(y, y_pred, target_names=self.class_names))

        return accuracy

    def analyze_feature_importance(self) -> pd.DataFrame:
        """分析并展示特征重要性

        Returns:
            包含特征名称和重要性的DataFrame
        """
        if not self.model:
            raise ValueError("模型尚未训练，请先调用train_model方法")

        importance_df = pd.DataFrame({
            '特征名称': self.feature_names,
            '重要性': self.model.feature_importances_
        }).sort_values(by='重要性', ascending=False)

        print("\n特征重要性分析:")
        print(importance_df)
        return importance_df

    def plot_tree(self, output_file: Optional[str] = None) -> Optional[graphviz.Source]:
        """可视化决策树

        Args:
            output_file: 输出文件路径（如'tree.png'或'tree.pdf'），不指定则仅返回可视化对象

        Returns:
            graphviz.Source对象，用于显示或保存图像
        """
        if not self.model:
            raise ValueError("模型尚未训练，请先调用train_model方法")

        try:
            dot_data = export_graphviz(
                self.model,
                out_file=None,
                feature_names=self.feature_names,
                class_names=self.class_names,
                filled=True,
                rounded=True,
                special_characters=True
            )
            graph = graphviz.Source(dot_data)

            if output_file:
                graph.render(output_file, format=output_file.split('.')[-1], cleanup=True)
                print(f"\n决策树已保存至: {output_file}")

            return graph

        except Exception as e:
            print(f"可视化决策树失败: {str(e)}")
            print("请确保已安装graphviz库和软件: pip install graphviz 并从官网下载安装程序")
            return None

    def run_pipeline(self, plot: bool = False, output_file: Optional[str] = None) -> None:
        """运行完整的模型 pipeline: 加载数据 -> 训练 -> 评估 -> 特征分析 -> 可视化（可选）

        Args:
            plot: 是否可视化决策树
            output_file: 决策树输出文件路径，仅当plot=True时有效
        """
        print("===== 开始运行决策树分类流程 =====")

        # 加载并划分数据
        x_train, x_test, y_train, y_test = self.load_and_split_data()
        print(f"数据加载完成 - 训练集样本数: {len(x_train)}, 测试集样本数: {len(x_test)}")

        # 训练模型
        self.train_model(x_train, y_train)
        print("模型训练完成")

        # 评估模型
        self.evaluate_model(x_train, y_train, "训练集")
        self.evaluate_model(x_test, y_test, "测试集")

        # 特征重要性分析
        self.analyze_feature_importance()

        # 可视化决策树
        if plot:
            self.plot_tree(output_file)

        print("\n===== 决策树分类流程完成 =====")


if __name__ == '__main__':
    # 实例化模型 - 可根据需要调整参数
    tree_model = IrisDecisionTree(
        test_size=0.3,
        random_state=123,
        criterion='gini'  # 可改为'entropy'尝试信息增益
    )

    # 运行完整流程，如需保存决策树可指定output_file，如output_file='iris_tree.pdf'
    tree_model.run_pipeline(plot=True)

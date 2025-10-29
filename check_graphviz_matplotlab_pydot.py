# -*- coding: utf-8 -*-
from sklearn import tree
from sklearn.datasets import load_iris
import graphviz

# 加载数据并训练简单决策树
iris = load_iris()
clf = tree.DecisionTreeClassifier(max_depth=3).fit(iris.data, iris.target)

# 生成决策树DOT数据
dot_data = tree.export_graphviz(
    clf,
    out_file=None,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)

'''
    方案1：保存为文件
    检查Graphviz路径配置（常见问题根源）,如果出现报错，需要下载安装Graphviz并添加安装路径到环境变量
    下载地址：https://graphviz.org/download/
'''
print("测试方案1：保存为文件...")
try:
    graph = graphviz.Source(dot_data)
    graph.render("iris_tree_test", format="pdf")  # 生成PDF
    print("方案1成功：已生成iris_tree.pdf")
except Exception as e:
    print(f"方案1失败：{str(e)}")

'''
    方案2：用matplotlib显示（依赖pydot）
'''
print("\n测试方案2：matplotlib显示...")
try:
    import pydot
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image

    graph = pydot.graph_from_dot_data(dot_data)[0]
    img = Image.open(BytesIO(graph.create_png()))
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    print("方案2成功：图像已显示")
except ImportError as e:
    print(f"方案2失败：缺少依赖 - {str(e)}（需安装pydot：pip install pydot）")
except Exception as e:
    print(f"方案2失败：{str(e)}")

'''
    方案3：IDE内置查看（如PyCharm/Jupyter）
    在PyCharm中启用科学模式查看,在PyCharm界面右键 -> 显示图（需要配置Graphviz路径）
'''
print("\n测试方案3：IDE内置查看...")
try:
    display = graphviz.Source(dot_data)
    print("方案3就绪：在支持的IDE中可直接查看（如Jupyter执行display；PyCharm科学模式）")
    # 若在Jupyter，取消下一行注释可直接显示
    # display
except Exception as e:
    print(f"方案3失败：{str(e)}")

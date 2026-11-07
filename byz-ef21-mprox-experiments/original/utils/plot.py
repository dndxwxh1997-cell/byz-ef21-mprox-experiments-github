import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

def line_plot(
        data: list,
        title: str = '', 
        xlabel: str = '', 
        ylabel: str = '',
        xscale: str = 'linear',
        yscale: str = 'linear',
        fontsize: int = 12,
        figsize: tuple = None,
        show_legend: bool = True,
        show_grid: bool = True,
        tight_layout: bool = False,
        save_path: str = '',
    ):
    """
    绘制折线图

    Args:
        data (list[dict]): 绘图数据配置列表
            单条曲线的配置为: {
                'x': list, 必填
                'y': list, 必填
                'marker': str | None, 可选 o + * . x s d ^ v > < p h
                'color': str | None, 可选 red #ff0000 (1, 0, 0)
                'linestyle': str | None, 可选 - -- -. : ''
                'label': str | None,
            }
        title (str, optional): 标题
        xlabel (str, optional): x轴标签
        ylabel (str, optional): y轴标签
        xscale (str, optional): x轴尺度, 可选 linear log symlog
        yscale (str, optional): y轴尺度, 可选 linear log symlog
        fontsize (int, optional): 绘图字体
        figsize (tuple, optional): 绘图尺寸
        show_legend (bool, optional): 是否展示图例
        show_grid (bool, optional): 是否展示网格
        tight_layout (bool, optional): 是否窄边框布局
        save_path (str, optional): 保存图表路径
    """

    # 页面尺寸
    if figsize: plt.figure(figsize=figsize)

    # 绘制多条折线
    for config in data:
        plt.plot(
            config['x'], 
            config['y'], 
            marker=config.get('marker', None),
            color=config.get('color', None),
            linestyle=config.get('linestyle', None),
            label=config.get('label', None),
            linewidth=2,
        )

    # 添加标题
    plt.title(title, y=-0.25, fontsize=fontsize)
    # xy轴标签
    plt.xlabel(xlabel, fontsize=fontsize, family='FangSong')
    plt.ylabel(ylabel, fontsize=fontsize, family='FangSong')
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    # xy轴尺度
    plt.xscale(xscale)
    plt.yscale(yscale)
    # plt.xlim(0, 1000)

    # 显示图例
    if show_legend: plt.legend(fontsize=fontsize)
    # if show_legend: plt.legend(loc='lower right', fontsize=fontsize)
    # 显示网格线
    if show_grid: plt.grid()
    # 窄边框布局
    if tight_layout: plt.tight_layout()

    # 保存图表
    if save_path: plt.savefig(save_path, dpi=300)
    # 显示图表
    plt.show()


def img_plot(
        imgs: list, 
        titles: list, 
        nrows: int = 1,
        ncols: int = 1,
        figsize: tuple = None,
        fontsize: int = 12,
    ):
    """
    绘制图片

    Args:
        imgs (list): 图片列表
        titles (list): 图片标签
        nrows (int, optional): 子图行数
        ncols (int, optional): 子图列数
        figsize (tuple, optional): 绘图尺寸
        fontsize (int, optional): 字体大小
    """
    
    if nrows * ncols <= 0:
        raise ValueError(f"子图数不合法: {nrows, ncols}")
    if len(imgs) == 0:
        raise ValueError(f"图片列表为空")
    
    # 子图划分
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)

    # 根据行列数的情况进行绘图
    if nrows == 1 and ncols == 1:
        # 灰度图像配置
        cmap = None
        if len(imgs[0].shape) == 2:
            cmap = 'gray'
        
        # 图像展示
        axes.imshow(imgs[0], cmap=cmap)
        axes.set_title(str(titles[0]), fontsize=fontsize)
        axes.axis('off')
    
    elif nrows == 1 or ncols == 1:
        for i in range(nrows * ncols):
            if i >= len(imgs):
                break
            
            # 灰度图像配置
            cmap = None
            if len(imgs[i].shape) == 2:
                cmap = 'gray'
            
            # 图像展示
            axes[i].imshow(imgs[i], cmap=cmap)
            axes[i].set_title(str(titles[i]), fontsize=fontsize)
            axes[i].axis('off')
    
    else:
        for i in range(nrows * ncols):
            if i >= len(imgs):
                break
            
            # 灰度图像配置
            cmap = None
            if len(imgs[i].shape) == 2:
                cmap = 'gray'
            
            # 图像展示
            axes[int(i / ncols)][i % ncols].imshow(imgs[i], cmap=cmap)
            axes[int(i / ncols)][i % ncols].set_title(str(titles[i]), fontsize=fontsize)
            axes[int(i / ncols)][i % ncols].axis('off')

    plt.show()


def dirichlet_plot(
        distribution: list,
        title: str = 'Dirichlet Distribution', 
        xlabel: str = 'Node', 
        ylabel: str = 'Label Proportion',
        fontsize: int = 12,
        figsize: tuple = None,
        show_legend: bool = True,
        show_grid: bool = False,
        tight_layout: bool = False,
        save_path: str = '',
    ):
    """
    绘制 dirichlet 分布 的标签堆叠柱状图，便于观察标签异构性

    Args:
        distribution (list): dirichlet分布，每个标签对应一行分布，对应标签在所有客户端上的概率，行求和 = 1
        title (str, optional): 标题
        xlabel (str, optional): x轴标签
        ylabel (str, optional): y轴标签
        fontsize (int, optional): 绘图字体
        figsize (tuple, optional): 绘图尺寸
        show_legend (bool, optional): 是否展示图例
        show_grid (bool, optional): 是否展示网格
        tight_layout (bool, optional): 是否窄边框布局
        save_path (str, optional): 保存图表路径
    """

    # 页面尺寸
    if figsize: plt.figure(figsize=figsize)

    # 标签数量，节点数量
    num_labels, num_nodes = len(distribution), len(distribution[0])
    # 初始化底部高度为0
    bottom = np.zeros(num_nodes)  
    # 绘制堆叠柱状图
    for i in range(num_labels):
        # 提取每个标签的数据
        label_data = distribution[i]
        # 绘制条形图，并将底部高度传递给下一个标签
        plt.bar(np.arange(num_nodes), label_data, bottom=bottom, label=f'Label {i}')
        # 更新底部高度
        bottom += label_data

    # 设置x轴标签
    plt.xticks([i for i in range(num_nodes)], [f'{i}' for i in range(num_nodes)])
    # 隐藏y轴坐标
    # plt.yticks([])

    # 添加标题
    plt.title(title, fontsize=fontsize)
    # xy轴标签
    plt.xlabel(xlabel, fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)

    # 显示图例
    if show_legend: plt.legend(fontsize=fontsize)
    # 显示网格线
    if show_grid: plt.grid()
    # 窄边框布局
    if tight_layout: plt.tight_layout()

    # 保存图表
    if save_path: plt.savefig(save_path, dpi=300)
    # 显示图表
    plt.show()


def graph_plot(
        node_num: int,
        graph_type: str = None,
        graph_edges: list = None,
        title: str = '', 
        with_labels: bool = True, 
        node_color: str = 'lightblue', 
        edge_color: str = 'gray', 
        edge_width: float = 1.5,
        fontsize: int = 12,
        node_size: int = 1500,
        save_path: str = '',
    ):
    """
    绘制无向图拓扑

    Args:
        node_num (int): 节点数
        graph_type (str, optional): 图类型，支持 complete ring star path wheel
        graph_edges (list, optional): 自定义边列表，结构如 [[0, 1], ...] 
        title (str, optional): 标题
        with_labels (bool, optional): 是否展示节点标签
        node_color (str, optional): 节点颜色
        edge_color (str, optional): 边颜色
        edge_width (float, optional): 边宽度
        fontsize (int, optional): 绘图字体
        node_size (int, optional): 节点大小
        save_path (str, optional): 保存图表路径
    """
    # 生成图和布局
    G = None
    pos = None
    # 优先使用固定拓扑
    if graph_type == 'complete':
        G = nx.complete_graph(node_num)
        pos = nx.circular_layout(G) 
    elif graph_type == 'ring':
        G = nx.cycle_graph(node_num)
        pos = nx.circular_layout(G) 
    elif graph_type == 'star':
        G = nx.star_graph(node_num - 1)
        pos = nx.shell_layout(G)
    elif graph_type == 'path':
        G = nx.path_graph(node_num)
        pos = nx.shell_layout(G)
    elif graph_type == 'wheel':
        G = nx.wheel_graph(node_num)
        # pos = nx.circular_layout(G)
    else:
        G = nx.Graph()
        # 添加节点
        for i in range(node_num):
            G.add_node(i)
        # 添加边
        for edge in graph_edges:
            G.add_edge(edge[0], edge[1])

    # 绘图
    nx.draw(
        G, 
        pos, 
        with_labels=with_labels, 
        node_color=node_color, 
        edge_color=edge_color, 
        width=edge_width,
        node_size=node_size, 
        font_size=fontsize,
    )
    
    # 添加标题
    plt.title(title, fontsize=fontsize)

    # 保存图表
    if save_path: plt.savefig(save_path, dpi=300)
    # 显示图表
    plt.show()
    
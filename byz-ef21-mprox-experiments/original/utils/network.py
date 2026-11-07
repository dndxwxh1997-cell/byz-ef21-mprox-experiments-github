import numpy as np


def undirected_network_ring(n):
    """
    生成环形无向图的邻接矩阵（对角线为0，无向边为1）
    
    Args:
        n (int): 节点个数

    Returns:
        ndarray: n*n 邻接矩阵
    """

    adjacency_matrix = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        # 节点依次连通
        j = (i + 1) % n
        adjacency_matrix[i][j] = 1
    
    # 无向图邻接矩阵是对称的
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T

    return adjacency_matrix


def undirected_network_star(n):
    """
    生成星形无向图的邻接矩阵（对角线为0，无向边为1）
    
    Args:
        n (int): 节点个数

    Returns:
        ndarray: n*n 邻接矩阵
    """

    adjacency_matrix = np.zeros((n, n), dtype=np.int32)
    for i in range(1, n):
        # 节点0 和其他所有节点连通
        adjacency_matrix[0][i] = 1
    
    # 无向图邻接矩阵是对称的
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T

    return adjacency_matrix


def undirected_network_complete(n):
    """
    生成完全无向图的邻接矩阵（对角线为0，无向边为1）
    
    Args:
        n (int): 节点个数

    Returns:
        ndarray: n*n 邻接矩阵
    """

    adjacency_matrix = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            # 所有节点都互相连通
            adjacency_matrix[i][j] = 1
    
    # 无向图邻接矩阵是对称的
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T

    return adjacency_matrix


def undirected_network_grid(row, col):
    """
    生成环形网格图的邻接矩阵（对角线为0，无向边为1）
    
    Args:
        row (int): 行数
        col (int): 列数

    Returns:
        ndarray: n*n 邻接矩阵
    """
    n = row * col
    adjacency_matrix = np.zeros((n, n), dtype=np.int32)
    for r in range(row):
        for c in range(col):
            # 当前网格点对应的节点下标
            i = r * col + c
            
            # 寻找右方和下方的两个节点
            if c + 1 < col:
                adjacency_matrix[i][i + 1] = 1
            if r + 1 < row:
                adjacency_matrix[i][i + col] = 1
    
    # 无向图邻接矩阵是对称的
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T

    return adjacency_matrix


def undirected_network_random(n, p):
    """
    生成随机无向图的邻接矩阵（对角线为0，无向边为1）

    Args:
        n (int): 节点个数
        p (float): erdos-renyi 模型的节点连通概率 [0, 1]，p > log(n)/n 则图几乎一定连通

    Returns:
        ndarray: n*n 邻接矩阵
    """
    
    adjacency_matrix = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            # 随机添加边
            if np.random.random() < p:
                adjacency_matrix[i][j] = 1
    
    # 无向图邻接矩阵是对称的
    adjacency_matrix = adjacency_matrix + adjacency_matrix.T

    # 检查连通性，不连通则递归重新生成
    if not is_connected(adjacency_matrix):
        return undirected_network_random(n, p)
    
    print(f'you can store the random adjacency matrix if needed: \n {adjacency_matrix} \n', flush=True)
    
    return adjacency_matrix


def is_connected(matrix):
    """
    判断邻接矩阵是否连通图

    Args:
        matrix (np.ndarray): n维邻接矩阵

    Returns:
        bool: 是否连通图
    """

    # 获取节点数量
    n = len(matrix)
    # 访问标记数组
    visited = np.zeros(n, dtype=bool)
    # dfs遍历
    stack = [0]
    while stack:
        node = stack.pop()
        if not visited[node]:
            visited[node] = True
            for i in range(n):
                if matrix[node][i] == 1 and not visited[i]:
                    stack.append(i)
    
    # 检查所有节点是否都被访问过
    return np.all(visited)

import time
import torch
import numpy as np
import copy
from proxop import L1Norm, MCP, SCAD


# 常用近端算子计算 prox_γf(x_0) = argmin_x { f(x) + 1/2γ * ||x - x_0||^2 }
# 更多近端算子可参考文档 https://proximity-operator.net/index.html


def prox_l1(state_dict, gamma=1.0, lamb=1.0):
    """
    L1范数 近端算子 f(x) = λ||x||_1

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        gamma (float): 近端算子系数，系数越小，则近端点越接近原始点，默认 1
        lamb (float, optional): L1范数前的系数，一般取小一些，默认 1

    Returns:
        dict: prox_γf(state_dict)
    """

    # start_time = time.time()

    # 获取模型参数，以确定参数格式
    prox = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in prox.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue

        # 计算prox
        res = prox[key].to(torch.device('cpu')).numpy()
        if not isinstance(res, np.ndarray):
            res = np.array([res])
        
        res = L1Norm().prox(res, gamma * lamb)
        if not isinstance(res, np.ndarray):
            res = np.array([res])
        
        prox[key] = torch.from_numpy(res)
    
    # print(f'l1-norm prox time cost: {(time.time() - start_time) * 1000} ms', flush=True)

    return prox


def prox_mcp(state_dict, gamma=1.0, lamb=2.0, theta=1.0):
    """
    MCP(minimax concave penalty) 近端算子

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        gamma (float): 近端算子系数，默认 1
        lamb (float, optional): MCP系数lambda，默认 2
        theta (float, optional): MCP系数theta，默认 1

    Returns:
        dict: prox_γf(state_dict)
    """

    # start_time = time.time()

    # 获取模型参数，以确定参数格式
    prox = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in prox.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue

        # 计算prox
        res = prox[key].to(torch.device('cpu')).numpy()
        if not isinstance(res, np.ndarray):
            res = np.array([res])
        
        res = MCP(lamb, theta).prox(res, gamma)
        if not isinstance(res, np.ndarray):
            res = np.array([res])
        
        prox[key] = torch.from_numpy(res)
    
    # print(f'mcp prox time cost: {(time.time() - start_time) * 1000} ms', flush=True)

    return prox


def prox_scad(state_dict, gamma=1.0, lamb=2.0, theta=3.0):
    """
    SCAD(smoothly clipped absolute deviation) 近端算子

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        gamma (float): 近端算子系数，默认 1
        lamb (float, optional): MCP系数lambda，默认 2
        theta (float, optional): MCP系数theta > 2，默认 3

    Returns:
        dict: prox_γf(state_dict)
    """

    # start_time = time.time()

    # 获取模型参数，以确定参数格式
    prox = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in prox.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue

        # 计算prox
        res = prox[key].to(torch.device('cpu')).numpy()
        if not isinstance(res, np.ndarray):
            res = np.array([res])

        res = SCAD(lamb, theta).prox(res, gamma)
        if not isinstance(res, np.ndarray):
            res = np.array([res])
        
        prox[key] = torch.from_numpy(res)
    
    # print(f'scad prox time cost: {(time.time() - start_time) * 1000} ms', flush=True)
    
    return prox
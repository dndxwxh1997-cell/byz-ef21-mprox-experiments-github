import torch
import numpy as np
import copy


def average_state_dict(state_dict_list):
    """
    模型聚合平均，权重均为 1/n
    """

    n = len(state_dict_list)
    return average_state_dict_weight(state_dict_list, np.full(n, 1 / n))


def average_state_dict_weight(state_dict_list, weight_list):
    """
    模型聚合平均，使用指定权重

    Args:
        state_dict_list (list): torch.nn.state_dict() 列表
        weight_list (list): 权重列表

    Returns:
        dict: 模型加权平均
    """

    # 获取首个模型参数，以确定参数格式
    state_dict_avg = copy.deepcopy(state_dict_list[0])

    # 遍历模型所有参数
    for key in state_dict_avg.keys():
        # 遍历其他模型列表
        for i in range(len(state_dict_list)):
            # 根据权重聚合模型
            state_dict_avg[key] = state_dict_avg[key].to(torch.device('cpu')) + state_dict_list[i][key].to(torch.device('cpu')) * weight_list[i]
        
        # 由于一开始使用了首个模型，所以聚合后需要减去
        state_dict_avg[key] = state_dict_avg[key].to(torch.device('cpu')) - state_dict_list[0][key].to(torch.device('cpu'))
    
    return state_dict_avg


def delta_state_dict(state_dict_1, state_dict_2):
    """
    计算模型差值，通常用于 梯度传输、控制变量

    Args:
        state_dict_1 (dict): torch.nn.state_dict() 模型参数1
        state_dict_2 (dict): torch.nn.state_dict() 模型参数2

    Returns:
        dict: 模型差值 delta = state_dict_1 - state_dict_2
    """

    # 获取模型参数，以确定参数格式
    state_dict_delta = copy.deepcopy(state_dict_1)

    # 遍历模型所有参数
    for key in state_dict_delta.keys():
        # 对应参数相减
        state_dict_delta[key] = state_dict_delta[key].to(torch.device('cpu')) - state_dict_2[key].to(torch.device('cpu'))
    
    return state_dict_delta


def sum_state_dict(state_dict_1, state_dict_2):
    """
    计算模型总和，通常用于 模型还原

    Args:
        state_dict_1 (dict): torch.nn.state_dict() 模型参数1
        state_dict_2 (dict): torch.nn.state_dict() 模型参数2

    Returns:
        dict: 模型总和 sum = state_dict_1 + state_dict_2
    """

    # 获取模型参数，以确定参数格式
    state_dict_sum = copy.deepcopy(state_dict_1)

    # 遍历模型所有参数
    for key in state_dict_sum.keys():
        # 对应参数相加
        state_dict_sum[key] = state_dict_sum[key].to(torch.device('cpu')) + state_dict_2[key].to(torch.device('cpu'))
    
    return state_dict_sum


def scale_state_dict(scale, state_dict):
    """
    计算模型缩放，通常用于 梯度计算

    Args:
        scale (float): 缩放系数
        state_dict (dict): torch.nn.state_dict() 模型参数

    Returns:
        dict: 模型缩放 res = scale * state_dict
    """
    
    # 获取模型参数，以确定参数格式
    state_dict_scale = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in state_dict_scale.keys():
        # 对应参数缩放
        state_dict_scale[key] = state_dict_scale[key].to(torch.device('cpu')) * scale
    
    return state_dict_scale


def norm_state_dict(state_dict, p=2, sqrt=True):
    """
    计算模型的矩阵范数，通常用于 模型共识性约束

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        p (int | float, optional): 范数的阶数，如 1 2 float('inf')
        sqrt (bool, optional): 是否开根号，使用2-范数一般不开根号

    Returns:
        float: 模型内所有矩阵的范数之和 norm(state_dict, p)
    """
    
    res = 0.0

    # 遍历模型所有参数
    for key in state_dict.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue
        
        # 对应参数计算范数
        norm = state_dict[key].float().norm(p)
        # 恢复开根号
        if not sqrt:
            norm = norm ** p
        
        res += norm
    
    return res.item()


def grad_state_dict(state_dict_init, state_dict_update, lr, step_num=1):
    """
    计算模型梯度，通过原始模型和更新模型计算得出

    Args:
        state_dict_init (dict): 原始模型
        state_dict_update (dict): 更新模型
        lr (float): 学习率
        step_num (int, optional): 模型迭代批次，默认 1

    Returns:
        dict: 模型梯度 grad = (state_dict_init - state_dict_update) / (lr * batch_num)
    """
    
    delta = delta_state_dict(state_dict_init, state_dict_update)
    grad = scale_state_dict(1 / (lr * step_num), delta)
    
    return grad


def get_device(gpu_id) -> torch.device:
    """
    获取gpu设备，对于多gpu的机器需要进行选择

    Args:
        gpu_id (int): gpu编号，从0开始

    Returns:
        torch.device: 计算设备
    """
    return torch.device("cuda:" + str(gpu_id) if torch.cuda.is_available() else "cpu")

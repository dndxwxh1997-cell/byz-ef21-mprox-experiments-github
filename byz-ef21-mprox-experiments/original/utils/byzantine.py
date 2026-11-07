import torch
import numpy as np
import copy

from utils.model import delta_state_dict, scale_state_dict, norm_state_dict


# 拜占庭攻击与防御


def agr_krum(state_dict_list, attacker_num, multi=1):
    """
    krum 聚合规则，过滤拜占庭攻击下的有效模型

    Args:
        state_dict_list (list): torch.nn.state_dict() 列表
        attacker_num (int, optional): 攻击者个数，必须保证 2f + 2 < n - c
        multi (int, optional): 多次选取个数 c，默认 1

    Returns:
        list: 过滤后的有效模型列表
    """

    # 1 两两计算模型之间的距离
    n = len(state_dict_list)
    distances = torch.zeros([n, n])
    for i in range(n):
        for j in range(n):
            # 计算模型差值的2-范数
            if i == j:
                distances[i, j] = 0.0
            else:
                distances[i, j] = norm_state_dict(delta_state_dict(state_dict_list[i], state_dict_list[j]), p=2, sqrt=False)
    
    # 2 计算每个模型的得分
    # 距离升序排序
    distances = torch.sort(distances, dim=1)[0]
    # 得分 = 距离最近的 n-f-1 个距离之和
    scores = torch.sum(distances[:, :n - attacker_num - 1], dim=1)

    # 3 获取得分最小的模型下标
    indices = torch.argsort(scores)[:multi]

    return [state_dict_list[i] for i in indices]


def attack_same_value(state_dict_list, attacker_num, mean=0.0, std=0.1):
    """
    same_value 攻击
    u_i = noise(mean, std)

    Args:
        state_dict_list (list): torch.nn.state_dict() 列表
        attacker_num (int, optional): 攻击者个数，必须保证 2f + 2 < n - c
        mean (float, optional): 高斯分布均值
        std (float, optional): 高斯分布标准差

    Returns:
        list: 随机攻击后的模型列表
    """

    # 1 随机指定待攻击模型
    n = len(state_dict_list)
    sample_index_list = np.random.choice([i for i in range(n)], attacker_num, replace=False)

    # 2 固定值攻击
    noise = torch.normal(mean, std, size=[1,])[0].item()
    for i in sample_index_list:
        state_dict = state_dict_list[i]
        for key in state_dict.keys():
            # 跳过BatchNorm参数
            if "running" in key or "num_batch" in key:
                continue

            state_dict[key] = state_dict[key].to(torch.device('cpu')).fill_(noise)

    return state_dict_list


def attack_sign_flipping(state_dict_list, attacker_num, mean=0.0, std=0.1):
    """
    sign_flipping 攻击
    u_i = -|noise(mean, std)| * u_i

    Args:
        state_dict_list (list): torch.nn.state_dict() 列表
        attacker_num (int, optional): 攻击者个数，必须保证 2f + 2 < n - c
        mean (float, optional): 高斯分布均值
        std (float, optional): 高斯分布标准差

    Returns:
        list: 随机攻击后的模型列表
    """

    # 1 随机指定待攻击模型
    n = len(state_dict_list)
    sample_index_list = np.random.choice([i for i in range(n)], attacker_num, replace=False)

    # 2 符号翻转攻击
    noise = torch.normal(mean, std, size=[1,])[0].item()
    if noise < 0:
        noise = -noise
    
    for i in sample_index_list:
        state_dict_list[i] = scale_state_dict(-noise, state_dict_list[i])

    return state_dict_list


def attack_gaussian(state_dict_list, attacker_num, mean=0.0, std=0.1):
    """
    gaussian 攻击
    u_i ~ noise(mean, std)|

    Args:
        state_dict_list (list): torch.nn.state_dict() 列表
        attacker_num (int, optional): 攻击者个数，必须保证 2f + 2 < n - c
        mean (float, optional): 高斯分布均值
        std (float, optional): 高斯分布标准差

    Returns:
        list: 随机攻击后的模型列表
    """

    # 1 随机指定待攻击模型
    n = len(state_dict_list)
    sample_index_list = np.random.choice([i for i in range(n)], attacker_num, replace=False)

    # 2 高斯攻击
    for i in sample_index_list:
        state_dict = state_dict_list[i]
        for key in state_dict.keys():
            # 跳过BatchNorm参数
            if "running" in key or "num_batch" in key:
                continue

            state_dict[key] = torch.normal(mean, std, size=state_dict[key].shape)

    return state_dict_list
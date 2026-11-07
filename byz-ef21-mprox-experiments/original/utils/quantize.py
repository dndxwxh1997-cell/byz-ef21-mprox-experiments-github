import torch
import numpy as np
import copy

# 模型量化

def quantize_topk(state_dict, k_ratio):
    """
    topk 量化

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        k_ratio (float): topk保留的比例 (0,1]

    Returns:
        dict: 模型量化 topk(state_dict)
    """

    state_dict_topk = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in state_dict_topk.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue

        # 将张量打平成一维
        size = state_dict_topk[key].size()
        flattened_tensor = state_dict_topk[key].to(torch.device('cpu')).view(-1)
        # 计算K值，提取绝对值较大的前K个元素
        k = int(k_ratio * flattened_tensor.size()[0])
        _, indices = torch.topk(torch.abs(flattened_tensor), k)
        # 保留前K个元素，其余元素设置为0
        zero_tensor = torch.zeros_like(flattened_tensor, dtype=flattened_tensor.dtype)
        zero_tensor.scatter_(-1, indices, flattened_tensor.gather(-1, indices))
        # 复原张量尺寸
        state_dict_topk[key] = zero_tensor.view(size)

    return state_dict_topk
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# 差分隐私


def dp_gaussian(state_dict, mean=0.0, std=0.1):
    """
    为模型添加高斯噪声

    Args:
        state_dict (dict): torch.nn.state_dict() 模型参数
        mean (float, optional): 高斯分布均值
        std (float, optional): 高斯分布标准差

    Returns:
        dict: 加噪声模型 res = state_dict + noise(mean, std)
    """
    
    # 获取模型参数，以确定参数格式
    state_dict_noise = copy.deepcopy(state_dict)

    # 遍历模型所有参数
    for key in state_dict_noise.keys():
        # 跳过BatchNorm参数
        if "running" in key or "num_batch" in key:
            continue
        
        # 对应参数缩放
        noise = torch.normal(mean, std, size=state_dict_noise[key].shape)
        state_dict_noise[key] = state_dict_noise[key].to(torch.device('cpu')) + noise
    
    return state_dict_noise


def attack_idlg(
        model: nn.Module, 
        grad: dict,
        images: torch.Tensor,
        labels: torch.Tensor, 
        k: int = 1, 
        lr: float = 0.01,
    ):
    """
    iDLG 攻击

    Args:
        model (nn.Module): 模型
        grad (dict): 真实梯度
        images (torch.Tensor): 初始图像，一般为随机图像
        labels (torch.Tensor): 真实标签，用以计算梯度
        k (int, optional): 迭代次数
        lr (float, optional): 迭代学习率

    Returns:
        torch.Tensor: 拟合出的伪造图像
    """

    # 初始化模型
    model.to(torch.device('cpu'))
    
    # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
    criterion = nn.CrossEntropyLoss()
    # criterion = nn.BCEWithLogitsLoss()
    # criterion = nn.MSELoss()
    criterion.to(torch.device('cpu'))

    # 1 初始化伪造图像和伪造标签
    # 应当优先使用随机图像，使用传入图像可保证多次运行结果相同
    # images_dummy = torch.randn_like(images, dtype=torch.float, requires_grad=True).to(torch.device('cpu'))
    images_dummy = copy.deepcopy(images)
    # 伪造标签在 DLG 攻击中使用，iDLG 攻击其实不需要
    labels_dummy = torch.zeros_like(labels, dtype=torch.float, requires_grad=True).to(torch.device('cpu'))

    # 指定对伪造数据的优化器
    optimizer = optim.LBFGS([images_dummy, labels_dummy], lr = lr, max_iter=1)

    # 2 通过获取的梯度迭代还原图像
    for i in range(k):
        def closure():
            # 使用伪造图像带入模型计算
            optimizer.zero_grad()
            outputs = model(images_dummy)
            # 计算损失，iDLG攻击时使用固定标签
            loss = criterion(outputs, labels)

            # 2.1 计算伪造数据的梯度
            grad_dummy = torch.autograd.grad(loss, model.parameters(), create_graph=True)

            # 2.2 计算伪造梯度与真实梯度的差值
            grad_diff = 0
            for gx, gy in zip(grad_dummy, grad): 
                grad_diff += ((gx - gy) ** 2).sum()

            # 2.3 对伪造图像执行梯度下降
            grad_diff.backward()
            print(f'iter {i}, iDLG attack diff: {grad_diff.item()}', flush=True)

            return grad_diff
        
        optimizer.step(closure)

    return images_dummy.detach()


def psnr(original, contrast):
    """
    计算原图像与复原图像的峰值信噪比 PSNR，单位 db
    通常 PSNR > 28 时，图象质量差异不太显著。PSNR > 35 时，肉眼分辨不出差异

    Args:
        original (ndarray): 原始图像
        contrast (ndarray): 复原图像

    Returns:
        float | ndarray: 峰值信噪比 PSNR
    """

    mse = np.mean((original - contrast) ** 2)
    # 彩色图像的均方误差要除以3
    if len(original.shape) == 3:
        mse = mse / 3
    # 无噪声情况
    if mse == 0:
        return 100
    # 有噪声情况，这里默认使用 8bit 像素值
    PIXEL_MAX = 2 ** 8 - 1
    PSNR = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return PSNR
import torch
from torchmetrics.regression import R2Score
from torchmetrics.classification import Accuracy


def r2(outputs: torch.Tensor, targets: torch.Tensor):
    """
    R2 (R-Square) 拟合优度，适用于回归任务

    Args:
        outputs (torch.Tensor): 输出值列表
        targets (torch.Tensor): 目标值列表

    Returns:
        float: R2分数
    """

    # 数据全部移动到cpu
    outputs_cpu = outputs.to(torch.device('cpu'))
    targets_cpu = targets.to(torch.device('cpu'))

    r2score = R2Score()
    return r2score(outputs_cpu, targets_cpu).item()


def acc(outputs: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    accuracy = TP+TN / TP+TN+FP+FN 准确率，适用于分类任务

    Args:
        outputs (torch.Tensor): 输出值列表
        targets (torch.Tensor): 目标值列表
        num_classes (int): 分类标签数

    Returns:
        float: acc 准确率
    """

    # 数据全部移动到cpu
    outputs_cpu = outputs.to(torch.device('cpu'))
    targets_cpu = targets.to(torch.device('cpu'))

    accuracy = Accuracy(task="multiclass", num_classes=num_classes)
    return accuracy(outputs_cpu, targets_cpu).item()
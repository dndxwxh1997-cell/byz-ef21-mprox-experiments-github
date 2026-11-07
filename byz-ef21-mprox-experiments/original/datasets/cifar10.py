import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from pathlib import Path

import config


class Cifar10Dataset(Dataset):
    """
    CIFAR10数据集，使用torch自带的
    
    包含 50000 个训练样本和 10000 个测试样本，图像尺寸 3 * 32 * 32 -> 标签 0-9
    """

    def __init__(
            self, 
            train=True, 
            download=True,
            ceil=-1,
            transform=transforms.Compose([
                transforms.ToTensor()
            ])
        ):
        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets/CIFAR10'
        # 数据库样本上限
        self.ceil = ceil
        
        # 获取数据集
        self.dataset = CIFAR10(
            root=self.root, 
            train=train, 
            download=download, 
            transform=transform
        )

        # 数据集分类标签
        self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    
    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
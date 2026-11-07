import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from pathlib import Path
import requests

import config


class FashionMnistDataset(Dataset):
    """
    FashionMnist数据集，使用torch自带的

    MNIST数据集过于简单，通常只用作初步验证，而对于真正的CV任务没有太大意义
    
    包含 60000 个训练样本和 10000 个测试样本，图像尺寸 1 * 28 * 28 -> 标签 0-9
    """

    def __init__(
            self, 
            train=True, 
            download=False,
            ceil=-1,
            transform=transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor()
            ])
        ):
        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets'
        # 数据库样本上限
        self.ceil = ceil
        
        # 获取数据集
        self.dataset = FashionMNIST(
            root=self.root, 
            train=train, 
            download=download, 
            transform=transform
        )

        # 数据集分类标签
        self.classes = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")


    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
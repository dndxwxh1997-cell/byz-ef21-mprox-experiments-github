import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import EMNIST
from pathlib import Path

import config


class EMnistDataset(Dataset):
    """
    EMNIST数据集，使用torch自带的，一般使用内部子集即可

    自动下载地址可能失败，手动下载 https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
    
    包含 814,255 个样本，图像尺寸 1 * 28 * 28 -> 标签 0-9/a-z/A-Z
    """

    def __init__(
            self, 
            train=True, 
            split='letters', 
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
        self.dataset = EMNIST(
            root=self.root, 
            split=split, 
            train=train, 
            download=download, 
            transform=transform
        )

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
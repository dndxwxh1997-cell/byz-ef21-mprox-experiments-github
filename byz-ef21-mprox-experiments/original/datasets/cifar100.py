import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100
from pathlib import Path

import config


class Cifar100Dataset(Dataset):
    """
    CIFAR100数据集，使用torch自带的
    
    包含 50000 个训练样本和 10000 个测试样本，每个标签有600张图片，图像尺寸 3 * 32 * 32 -> 标签 0-9
    """

    def __init__(
            self, 
            train=True, 
            download=False,
            ceil=-1,
            transform=transforms.Compose([
                transforms.ToTensor()
            ])
        ):
        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets/CIFAR100'
        # 数据库样本上限
        self.ceil = ceil
        
        # 获取数据集
        self.dataset = CIFAR100(
            root=self.root, 
            train=train, 
            download=download, 
            transform=transform
        )

        # 数据集分类标签
        self.classes = (
            'apple', 'aquarium fish', 
            'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 
            'camel', 'can', 'castle', 'caterpillar', 'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 
            'dinosaur', 'dolphin', 
            'elephant', 
            'flatfish', 'forest', 'fox', 
            'girl', 
            'hamster', 'house', 
            'kangaroo', 'keyboard', 
            'lamp', 'lawn mower', 'leopard', 'lion', 'lizard', 'lobster', 
            'man', 'maple tree', 'motorcycle', 'mountain', 'mouse', 'mushroom', 
            'oak tree', 'orange', 'orchid', 'otter', 
            'palm tree', 'pear', 'pickup truck', 'pine tree', 'plain', 'plate', 'poppy', 'porcupine', 'possum', 
            'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 
            'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet pepper', 
            'table', 'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip', 'turtle', 
            'wardrobe', 'whale', 'willow tree', 'wolf', 'woman', 'worm'
        )

    
    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
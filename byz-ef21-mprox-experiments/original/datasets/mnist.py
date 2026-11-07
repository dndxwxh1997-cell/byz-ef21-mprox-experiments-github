import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import MNIST
from pathlib import Path

import config


class MnistDataset(Dataset):
    """
    MNIST数据集，使用torch自带的
    
    包含 60000 个训练样本和 10000 个测试样本，图像尺寸 1 * 28 * 28 -> 标签 0-9
    """

    def __init__(
            self, 
            train=True, 
            download=False,
            ceil=-1,
            label_dict=None,
            transform=transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor()
            ])
        ):
        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets'
        # 数据库样本上限
        self.ceil = ceil
        # 标签字典筛选
        self.label_dict = label_dict
        
        # 获取数据集
        self.dataset = MNIST(
            root=self.root, 
            train=train, 
            download=True,
            transform=transform,

        )

        # 根据标签字典筛选
        self.label_filter()


    def label_filter(self):
        """
        根据标签字典筛选，可根据需要选择特定标签的样本
        """

        if self.label_dict == None:
            return
        
        # 获取所有label下的样本索引
        label_index_dict = {}
        for i in range(len(self.dataset)):
            label = int(self.dataset[i][1])
            
            if label in label_index_dict:
                label_index_dict[label].append(i)
            else:
                label_index_dict[label] = [i]
        
        # 遍历标签字典 label: num
        self.dataset_filter_list = []
        for label, num in self.label_dict.items():
            # 对应标签样本获取指定条数
            sample_index_list = label_index_dict[int(label)][:num]
            self.dataset_filter_list += sample_index_list
        
        # 修改ceil
        self.ceil = len(self.dataset_filter_list)


    def __getitem__(self, index):
        # 优先使用标签字典筛选结果
        if hasattr(self, 'dataset_filter_list'):
            index = self.dataset_filter_list[index]

        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
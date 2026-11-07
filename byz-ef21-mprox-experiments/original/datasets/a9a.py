
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import requests

import config

class A9aDataset(Dataset):
    """
    A9A数据集，通过14个特征值来判断一个人年薪是否超过50k
    
    下载链接 https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html
    
    包含 32,561 个训练样本和 16,281 个测试样本，特征数 123 -> 标签 01
    """

    def __init__(
            self, 
            train=True, 
            download=False,
            ceil=-1,
        ):

        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets/A9A'
        # 数据库样本上限
        self.ceil = ceil

        # 下载数据集
        if download:
            self.download()

        # 选择数据集
        path = self.root / 'a9a.txt'
        if not train:
            path = self.root / 'a9a.t.txt'
        
        with open(path, 'r') as f:
            lines = f.readlines()
        
        # 数据集预处理
        self.dataset = []
        for line in lines:
            # 获取单行数据
            values = line.strip().split(' ')

            # 标签:特征 映射
            row = [0] * (1 + 123)

            # 标签改为01
            label = int(values[0])
            if label == 1:
                row[0] = 1

            # 14个特征值映射为123维
            # 参考 https://blog.csdn.net/qq_34755987/article/details/85078484
            for i in range(1, len(values)):
                feature_index = int(values[i][:-2])
                row[feature_index] = 1

            self.dataset.append(row)


    def __getitem__(self, index):
        features = np.array(self.dataset[index][1:], dtype=np.float32)
        labels = np.array(self.dataset[index][0], dtype=np.int64)

        return torch.from_numpy(features), torch.from_numpy(labels)

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
    
    def download(self):
        self.root.mkdir(parents=True, exist_ok=True)

        train_path = self.root / 'a9a.txt'
        test_path = self.root / 'a9a.t.txt'

        # 训练集
        if train_path.exists():
            print(f"a9a.txt is downloaded")
        else:
            response = requests.get('https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a')
            if response.status_code == 200:
                with open(train_path, 'wb') as f:
                    f.write(response.content)
                print("a9a.txt download completed")
            else:
                print("a9a.txt download failed")

        # 测试集
        if test_path.exists():
            print(f"a9a.t.txt 已下载")
        else:
            response = requests.get('https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a.t')
            if response.status_code == 200:
                with open(test_path, 'wb') as f:
                    f.write(response.content)
                print("a9a.t.txt download completed")
            else:
                print("a9a.t.txt download failed")
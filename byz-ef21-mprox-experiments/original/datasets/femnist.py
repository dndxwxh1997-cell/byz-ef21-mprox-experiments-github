from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from torchvision.datasets import utils
from pathlib import Path

import config

class FeMnistDataset(Dataset):
    """
    FeMnist数据集，适用于联邦学习的手写数据集，保留了额外的作者信息
    
    包含 817,851 个样本，按照28划分训练集和测试集合，图像尺寸 1 * 28 * 28 -> 标签 0-9/A-Z/a-z
    
    请注意，该数据集的读取需要占用约20G内存，建议在服务器运行
    """

    def __init__(
            self, 
            train=True, 
            download=False,
            ceil=-1,
            resize=(32, 32),
            flat=False,
        ):

        # 数据集所在根目录
        self.root = Path(config.PROJECT_DIR) / 'datasets/FEMNIST'
        self.train_file = self.root / 'raw/femnist_train.pt'
        self.test_file = self.root / 'raw/femnist_test.pt'
        self.user_list = self.root / 'raw/femnist_user_keys.pt'

        # 数据库样本上限
        self.ceil = ceil

        # 下载数据集
        if download:
            self.download()
        
        # 选择数据集
        if train:
            data_file = self.train_file
        else:
            data_file = self.test_file

        # 数据集预处理
        self.dataset = []
        data_targets_users = torch.load(data_file)
        self.imgs, self.targets, self.users = torch.Tensor(data_targets_users[0]), torch.Tensor(data_targets_users[1]), data_targets_users[2]
        for i in range(len(self.imgs)):
            img, target, user = self.imgs[i].view(28, 28), int(self.targets[i]), self.users[i]
            # 图片预处理，默认放缩到 (32,32)
            if resize:
                img = F.interpolate(img.unsqueeze(0).unsqueeze(0), size=resize).squeeze(0).squeeze(0)
                img = img.unsqueeze(0)
            # 也可打平到一维，适合线性模型
            if flat:
                img = img.view(-1)
            
            # 记录三元组 图片-标签-用户 
            self.dataset.append((img, target, user))
            
        # 保存用户id（字符串），关系到特征异质性的划分
        self.user_ids = torch.load(self.user_list)

        # ↓↓↓ 新增：按 writer 分组 + 用 ceil 选择 writer 数 ↓↓↓
        from collections import defaultdict
        import random
        groups = defaultdict(list)
        for item in self.dataset:
            groups[item[2]].append(item)  # item[2] = user

        users_sorted = sorted(groups.keys())  # 先排序保证确定性
        rng = random.Random(0)  # 固定 seed
        rng.shuffle(users_sorted)

        # 按打乱后的 writer 顺序拼接，遇到 ceil 就停
        selected = []
        for u in users_sorted:
            if self.ceil > 0 and len(selected) >= self.ceil:
                break
            selected.extend(groups[u])
        self.dataset = selected

        # 记录每个样本对应的 writer，供后续 by-writer 切分使用
        self.sample_users = [item[2] for item in self.dataset]
        # ↑↑↑ 新增结束 ↑↑↑


    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        max_len = len(self.dataset)
        # 通过ceil控制使用部分数据集
        if self.ceil <= 0 or self.ceil > max_len:
            return len(self.dataset)
        
        return self.ceil
    
    def download(self):
        # 数据集下载，感谢 GwenLegate 开源
        download_link = 'https://media.githubusercontent.com/media/GwenLegate/femnist-dataset-PyTorch/main/femnist.tar.gz'
        file_md5 = 'a8a28afae0e007f1acb87e37919a21db'

        # 检查目录是否存在
        raw_dir = self.root / 'raw'
        if not raw_dir.exists():
            raw_dir.mkdir(parents=True)
        # 检查解压文件是否存在
        if self.train_file.exists() and self.test_file.exists() and self.user_list.exists():
            print('femnist is downloaded and extracted')
            return

        # 下载数据集压缩包并解压，源文件大约207M
        utils.download_and_extract_archive(
            url=download_link, 
            download_root=raw_dir, 
            filename=download_link.split('/')[-1], 
            md5=file_md5
        )


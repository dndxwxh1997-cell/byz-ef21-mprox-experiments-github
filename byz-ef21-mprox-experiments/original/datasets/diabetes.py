import torch
from torch.utils.data import Dataset
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split


class DiabetesDataset(Dataset):
    """
    糖尿病数据集，使用sklearn自带的

    常用sklearn数据集 https://blog.csdn.net/weixin_43848614/article/details/111003492
    
    包含 442 个训练样本，特征数 10 -> 回归值
    """

    def __init__(
            self, 
            train=True, 
        ):

        # 获取数据集
        iris = load_diabetes()
        X = iris.data
        y = iris.target

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 转换为 PyTorch 张量
        X_train = torch.FloatTensor(X_train)
        y_train = torch.LongTensor(y_train)
        X_test = torch.FloatTensor(X_test)
        y_test = torch.LongTensor(y_test)

        # 选择数据集
        if train:
            self.dataset = list(zip(X_train, y_train))
        else:
            self.dataset = list(zip(X_test, y_test))
    
    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)
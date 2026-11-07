import copy
from datetime import datetime
import queue
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

import config
from utils.model import average_state_dict
from utils.evaluate import acc, r2

class DecentralizedLearning(object):
    """
    去中心化学习基类
    """

    def __init__(
            self,
            name: str,
            epoch_num: int,
            client_num: int,
            client_dataset_list: list,
            test_dataset: Dataset,
            adjacency_matrix: np.ndarray,
            model: nn.Module,
            model_save_path: str,
            device: torch.device,
            config: dict,
    ):
        # 框架名称
        self.name = name
        # 通信轮次
        self.epoch_num = epoch_num
        # 客户端数量
        self.client_num = client_num
        # 客户端数据集列表
        self.client_dataset_list = client_dataset_list
        # 测试数据集列表
        self.test_dataset = test_dataset
        # 图邻接矩阵
        self.adjacency_matrix = adjacency_matrix
        # 训练模型
        self.model = model
        # 模型保存路径
        self.model_save_path = model_save_path
        # 计算设备选择 CPU 或 GPU
        self.device = device
        # 附加配置
        self.config = config

        # 全局初始化
        self.global_init()


    def global_init(self):
        """
        全局配置初始化，为节点配置传输信道、局部模型等私有数据

        子类可自行拓展
        """

        # 初始化过程数据
        self.record_data = {
            # 每轮所有节点的平均训练损失
            'epoch_train_loss': [0.0 for _ in range(self.epoch_num)],
            # 每轮最新模型的测试损失
            'epoch_test_loss': [0.0 for _ in range(self.epoch_num)],
            # 每轮最新模型的测试分数
            'epoch_test_score': [0.0 for _ in range(self.epoch_num)],
        }
        
        # 初始化客户端节点配置
        self.client_config_list = []
        for i in range(self.client_num):
            client_config = {
                'type': 'client',
                'index': i,
                # 数据接收队列
                'queue': queue.Queue(),
                'model': copy.deepcopy(self.model),
                'dataset': self.client_dataset_list[i]
            }
            
            self.client_config_list.append(client_config)


    def start(self):
        """
        启动去中心化学习
        """

        print(f'-- {self.name} start --', flush=True)

        # 1 开始训练
        self.train()
        
        # 2 保存训练后的模型
        if not self.model_save_path:
            time_format = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.model_save_path = Path(config.PROJECT_DIR) / 'pretrain' / f'model_{time_format}.pth'
        torch.save(self.get_latest_model().state_dict(), self.model_save_path)
        print(f'save model: {self.model_save_path}\n', flush=True)

        # 3 展示训练记录数据
        print(f'train record data: \n {self.record_data} \n', flush=True)

        print(f'-- {self.name} complete --', flush=True)


    def train(self):
        """
        训练逻辑，用于拟合全局模型
        """

        pass


    def test(self):
        """
        测试逻辑，用于跟踪训练过程
        """

        # 获取平均模型
        test_model = self.get_latest_model()
        test_model.to(self.device)
        test_model.eval()

        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.BCEWithLogitsLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 准备测试数据集
        test_loader = DataLoader(self.test_dataset, batch_size=100, shuffle=False)
        num_classes = 0
        # 记录测试输出
        batch_loss = 0.0
        batch_num = 0
        all_outputs = torch.tensor([]).to(self.device)
        all_targets = torch.tensor([]).to(self.device)

        for data in test_loader:
            # 计算模型输出
            images, labels = data[0], data[1]
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = test_model(images)
            
            # 分类任务输出需要转换为标签
            loss = criterion(outputs, labels)
            num_classes = len(outputs[0])
            max_values, outputs = torch.max(outputs, dim=1)

            # 二分类任务输出标签通过 0 判断
            # outputs = outputs.squeeze()
            # labels = labels.to(torch.float32)
            # loss = criterion(outputs, labels)
            # num_classes = 2
            # outputs[outputs >  0] = 1
            # outputs[outputs <= 0] = 0

            # 汇总测试损失
            batch_loss += loss.item()
            batch_num += 1

            # 汇总输出结果
            all_outputs = torch.cat((all_outputs, outputs), dim=0)
            all_targets = torch.cat((all_targets, labels), dim=0)
        
        # 计算测试损失
        batch_loss = batch_loss / batch_num

        # 计算测试分数，一般使用 acc（分类任务） 或 r2（回归任务）
        score = acc(all_outputs, all_targets, num_classes)
        # score = r2(all_outputs, all_targets)

        return batch_loss, score


    def get_latest_model(self):
        """
        获取最新模型，默认获取所有节点模型的平均值
        """

        model = copy.deepcopy(self.model)

        client_state_dict_list = [client_config['model'].state_dict() for client_config in self.client_config_list]
        state_dict_avg = average_state_dict(client_state_dict_list)
        model.load_state_dict(state_dict_avg)

        return model
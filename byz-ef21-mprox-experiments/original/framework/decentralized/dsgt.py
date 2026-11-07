import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.decentralized.base import DecentralizedLearning
from utils.model import average_state_dict_weight, sum_state_dict, delta_state_dict, scale_state_dict, grad_state_dict


class DSGT(DecentralizedLearning):
    """
    DSGT框架，SGD + GT + 邻接节点聚合

    通过梯度跟踪解决数据异构性
    """

    def __init__(
            self,
            epoch_num: int,
            client_num: int,
            client_dataset_list: list,
            test_dataset: Dataset,
            adjacency_matrix: np.ndarray,
            model: nn.Module,
            model_save_path: str = None,
            device: torch.device = torch.device('cpu'),
            config: dict = {
                'local_lr': float,
                'local_batch': int,
            },
    ):
        super(DSGT, self).__init__(
            name='DSGT',
            epoch_num=epoch_num,
            client_num=client_num,
            client_dataset_list=client_dataset_list,
            test_dataset=test_dataset,
            adjacency_matrix=adjacency_matrix,
            model=model,
            model_save_path=model_save_path,
            device=device,
            config=config,
        )


    def global_init(self):
        """
        拓展节点初始化逻辑
        """

        # 基本初始化
        super(DSGT, self).global_init()

        # 初始化节点聚合的权重矩阵
        n = len(self.adjacency_matrix)
        self.weight_matrix = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if self.adjacency_matrix[i][j] == 0:
                    continue
                # weight_matrix[i][j] = 节点i 聚合 邻接节点j 的权重 = 节点样本数量的比重
                self.weight_matrix[i][j] = len(self.client_config_list[j]["dataset"])
            
            # 计算比重，行元素之和 = 1
            self.weight_matrix[i] /= np.sum(self.weight_matrix[i])


    def train(self):
        # 0 客户端初始化
        for client in range(self.client_num):
            self.client_init(client)
        
        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)
            
            # 1 客户端通信
            for client in range(self.client_num):
                self.client_communicate(client, epoch)

            # 2 客户端聚合
            for client in range(self.client_num):
                self.client_aggregate(client, epoch)

            # 3 客户端更新
            for client in range(self.client_num):
                self.client_update(client, epoch)
            
            # 4 轮次测试
            loss, score = self.test()
            self.record_data['epoch_test_loss'][epoch] = loss
            self.record_data['epoch_test_score'][epoch] = score
            print(f'epoch {epoch}, test loss: {loss}, test score: {score}', flush=True)

            print(f'epoch {epoch}, train complete \n', flush=True)


    def client_init(self, index):
        """
        客户端初始化变量
        """
        
        client_config = self.client_config_list[index]
        
        # 获取本地训练参数
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取本地数据集
        dataset = client_config['dataset']
        # 获取本地模型
        model = copy.deepcopy(client_config['model'])
        model.to(self.device)
        model.train()

        # 优化器，一般使用 SGD
        optimizer = optim.SGD(model.parameters(), lr = local_lr)
        # optimizer = optim.Adam(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 获取单个数据
        train_loader = DataLoader(dataset, batch_size=local_batch, shuffle=True)
        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            break

        # x_i = x, y_i = g_i = grad(x_i)
        client_config["x"] = scale_state_dict(1.0, client_config['model'].state_dict())
        client_config["g"] = grad_state_dict(client_config['x'], model.state_dict(), local_lr)
        client_config["y"] = scale_state_dict(1.0, client_config['g'])


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """
        
        # 获取本地训练参数
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型
        model = self.client_config_list[index]['model']

        # 获取本轮变量
        g = self.client_config_list[index]['g']
        x_avg = self.client_config_list[index]['x_avg']
        y_avg = self.client_config_list[index]['y_avg']

        # 优化器，一般使用 SGD
        optimizer = optim.SGD(model.parameters(), lr = local_lr)
        # optimizer = optim.Adam(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 1 更新 x
        x_next = delta_state_dict(x_avg, scale_state_dict(local_lr, y_avg))
        model.load_state_dict(copy.deepcopy(x_next))
        model.to(self.device)
        model.train()
        
        # 2 本地迭代，此处只为获得梯度
        train_loader = DataLoader(dataset, batch_size=local_batch, shuffle=True)
        batch_loss = 0.0
        batch_num = 0
        step_count = 0
        for images, labels in train_loader:
            # 获取数据集
            images, labels = images.to(self.device), labels.to(self.device)
            # 模型更新
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_loss += loss.item()
            batch_num += 1

            # 记录梯度下降的次数
            step_count += 1

            # 严格做一次梯度下降
            # break
        
        batch_loss /= batch_num
        print(f'epoch {epoch}, client {index}, train loss: {batch_loss}', flush=True)
        
        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += batch_loss / self.client_num

        # 3 更新变量
        g_next = grad_state_dict(x_next, model.state_dict(), local_lr, step_count)
        y_next = sum_state_dict(y_avg, delta_state_dict(g_next, g))
        
        self.client_config_list[index]['x'] = x_next
        self.client_config_list[index]['g'] = g_next
        self.client_config_list[index]['y'] = y_next

        model.load_state_dict(copy.deepcopy(x_next))


    def client_communicate(self, index, epoch):
        """
        客户端通信逻辑，通常在本地更新之后
        """

        # 记录邻接节点的索引
        neighbor_index_list = np.nonzero(self.weight_matrix[index])[0]

        # 发送本地模型到邻接节点
        for neighbor_index in neighbor_index_list:
            neighbor_queue = self.client_config_list[neighbor_index]['queue']
            neighbor_queue.put({
                'index': index,
                'x': copy.deepcopy(self.client_config_list[index]['x']),
                'y': copy.deepcopy(self.client_config_list[index]['y']),
            })


    def client_aggregate(self, index, epoch):
        """
        客户端聚合逻辑，通常在数据通信之后
        """

        # 获取客户端信道
        client_queue = self.client_config_list[index]['queue']

        # 记录邻接节点的模型参数
        neighbor_index_list = np.nonzero(self.weight_matrix[index])[0]
        neighbor_x_list = [None for _ in range(self.client_num)]
        neighbor_y_list = [None for _ in range(self.client_num)]

        # 聚合邻接节点模型
        for _ in range(len(neighbor_index_list)):
            neighbor_upload_data = client_queue.get()
            neighbor_x_list[neighbor_upload_data['index']] = neighbor_upload_data['x']
            neighbor_y_list[neighbor_upload_data['index']] = neighbor_upload_data['y']

        # 更新本地模型
        x_avg = average_state_dict_weight(
            [neighbor_x_list[neighbor_index] for neighbor_index in neighbor_index_list], 
            [self.weight_matrix[index][neighbor_index] for neighbor_index in neighbor_index_list]
        )
        y_avg = average_state_dict_weight(
            [neighbor_y_list[neighbor_index] for neighbor_index in neighbor_index_list], 
            [self.weight_matrix[index][neighbor_index] for neighbor_index in neighbor_index_list]
        )
        
        self.client_config_list[index]['x_avg'] = x_avg
        self.client_config_list[index]['y_avg'] = y_avg
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict_weight, sum_state_dict, delta_state_dict, scale_state_dict
from utils.dp import dp_gaussian


class FedAvg(FederatedLearning):
    """
    FedAvg框架，SGD + 本地多次迭代 + 客户端采样训练 + 全局模型聚合

    一般情况下，server_lr = 1 可满足大部分需求 
    """

    def __init__(
            self,
            epoch_num: int,
            client_num: int,
            client_dataset_list: list,
            test_dataset: Dataset,
            model: nn.Module,
            model_save_path: str = None,
            device: torch.device = torch.device('cpu'),
            config: dict = {
                'client_sample_rate': float,
                'local_epoch_num': int,
                'local_lr': float,
                'server_lr': float,
                'local_batch': int,
                'enable_dp': bool,
            },
    ):
        super(FedAvg, self).__init__(
            name='FedAvg',
            epoch_num=epoch_num,
            client_num=client_num,
            client_dataset_list=client_dataset_list,
            test_dataset=test_dataset,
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
        super(FedAvg, self).global_init()

        # 计算 节点聚合权重 = 本地样本数量 / 全局样本总数
        total_dataset_len = 0
        for client_config in self.client_config_list:
            dataset_len = len(client_config["dataset"])
            total_dataset_len += dataset_len
            client_config["weight"] = dataset_len
        
        for client_config in self.client_config_list:
            client_config["weight"] /= total_dataset_len
        
        # 配置客户端聚合权重
        self.server_config['client_weight_list'] = [client_config['weight'] for client_config in self.client_config_list]
        self.server_config['client_weight_list'] = torch.from_numpy(np.array(self.server_config['client_weight_list']))
        
        # 记录客户端模型参数，未采样的客户端使用保留的数据即可
        client_state_dict_list = []
        for client_config in self.client_config_list:
            client_config['model'].to(self.device)
            client_state_dict_list.append(copy.deepcopy(client_config['model'].state_dict()))
        self.server_config['client_state_dict_list'] = client_state_dict_list

        # 计算每轮通信时，服务器随机抽取客户端的数量
        m = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(m, self.client_num))


    def train(self):
        # 获取客户端采样个数
        m = self.server_config['client_sample_num']

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 服务端采样激活
            self.client_sample_list = np.random.choice([i for i in range(self.client_num)], m, replace=False)
            self.server_dispatch(epoch)
            
            # 2 客户端更新
            for client in self.client_sample_list:
                self.client_update(client, epoch)

            # 3 客户端上传
            for client in self.client_sample_list:
                self.client_upload(client, epoch)

            # 4 服务端聚合
            self.server_aggregate(epoch)
            
            # 5 轮次测试
            loss, score = self.test()
            self.record_data['epoch_test_loss'][epoch] = loss
            self.record_data['epoch_test_score'][epoch] = score
            print(f'epoch {epoch}, test loss: {loss}, test score: {score}', flush=True)

            print(f'epoch {epoch}, train complete \n', flush=True)


    def server_aggregate(self, epoch):
        """
        服务端聚合逻辑，通常在客户端上传之后
        """

        # 获取服务端训练步长
        server_lr = self.config['server_lr']
        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型
        server_model = self.server_config['model']
        server_model.to(self.device)
        server_model.eval()
        # 获取客户端采样个数
        m = self.server_config['client_sample_num']
        # 获取客户端模型聚合参数
        client_state_dict_list = self.server_config['client_state_dict_list']
        client_weight_list = self.server_config['client_weight_list']

        # 收集选中客户端的模型参数
        for _ in range(m):
            client_upload_data = server_queue.get()
            self.server_config['client_state_dict_list']
            client_state_dict_list[client_upload_data['index']] = client_upload_data['state_dict']

        # 服务端聚合更新
        delta_state_dict_avg = average_state_dict_weight(client_state_dict_list, client_weight_list)
        x_next = sum_state_dict(server_model.state_dict(), scale_state_dict(server_lr, delta_state_dict_avg))
        server_model.load_state_dict(x_next)


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']

        # 选中客户端分发最新模型参数
        for client_index in self.client_sample_list:
            self.client_config_list[client_index]['queue'].put({
                'type': 'active',
                'state_dict': copy.deepcopy(server_model.state_dict()),
            })
        print(f'epoch {epoch}, server select client: {self.client_sample_list}', flush=True)

        # 选中客户端更新本地参数
        for client_index in self.client_sample_list:
            server_active_data = self.client_config_list[client_index]['queue'].get()
            model = self.client_config_list[client_index]['model']
            model.load_state_dict(server_active_data['state_dict'])


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取客户端采样个数
        m = self.server_config['client_sample_num']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()

        # 优化器，一般使用 SGD
        optimizer = optim.SGD(model.parameters(), lr = local_lr)
        # optimizer = optim.Adam(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 对于L1非光滑项，可获取次梯度
        # criterion2 = nn.L1Loss()
        # criterion2.to(self.device)

        # 1 保存初始模型
        self.client_config_list[index]['init_state_dict'] = copy.deepcopy(model.state_dict())
        
        # 2 本地迭代
        local_epoch_loss_list = []
        for local_epoch in range(local_epoch_num):
            # 获取batch分批训练
            train_loader = DataLoader(dataset, batch_size=local_batch, shuffle=True)
            batch_loss = 0.0
            batch_num = 0
            for images, labels in train_loader:
                # 获取数据集
                images, labels = images.to(self.device), labels.to(self.device)
                # 模型更新
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)

                # L1损失计算，模拟复合问题的次梯度下降
                # loss_l1 = 0
                # for param in model.parameters():
                #     loss_l1 += criterion2(param, torch.zeros_like(param)) 
                # loss = loss + loss_l1 * 0.001

                loss.backward()
                optimizer.step()

                batch_loss += loss.item()
                batch_num += 1

                # 严格做一次梯度下降
                break
            
            batch_loss /= batch_num
            local_epoch_loss_list.append(batch_loss)
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)
    
        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += sum(local_epoch_loss_list) / len(local_epoch_loss_list) / m


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        
        # 获取本地模型
        model = self.client_config_list[index]['model']
        init_state_dict = self.client_config_list[index]['init_state_dict']

        # 客户端上传 Δx_i^t = x_i^t,K - x_i^t
        delta = delta_state_dict(model.state_dict(), init_state_dict)

        # 可选DP操作
        if self.config['enable_dp']:
            # 衰减系数
            R = 1
            delta = dp_gaussian(delta, mean=0, std=0.00001 * (R ** (epoch / 2)))

        server_queue.put({
            'index': index,
            'state_dict': delta,
        })
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict
from utils.byzantine import agr_krum, attack_same_value, attack_sign_flipping, attack_gaussian

class FedProx(FederatedLearning):
    """
    FedProx框架，Prox + 客户端采样聚合
    一定程度解决了系统异构性和数据异构性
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
                'local_lr': float,
                'local_prox_mu': float,
                'local_batch': int,
                'byzantine_attack': bool,
            },
    ):
        super(FedProx, self).__init__(
            name='FedProx',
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
        super(FedProx, self).global_init()

        # 计算每轮通信时，服务器随机抽取客户端的数量
        k = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(k, self.client_num))


    def train(self):
        # 获取客户端采样个数
        k = self.server_config['client_sample_num']

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 服务端采样激活
            self.client_sample_list = np.random.choice([i for i in range(self.client_num)], k, replace=False)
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

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型
        server_model = self.server_config['model']
        server_model.to(self.device)
        server_model.eval()
        # 获取客户端采样个数
        k = self.server_config['client_sample_num']

        # 收集选中客户端的模型参数
        selected_client_state_dict_list = []
        for _ in range(k):
            client_upload_data = server_queue.get()
            selected_client_state_dict_list.append(client_upload_data['state_dict'])

        # 可选拜占庭攻击
        if self.config['byzantine_attack']:
            attack_num = 2
            remain_num = 4
            
            # 攻击
            print(f'epoch {epoch}, byzantine attack {attack_num} client', flush=True)
            selected_client_state_dict_list = attack_same_value(selected_client_state_dict_list, attack_num)
            # selected_client_state_dict_list = attack_sign_flipping(selected_client_state_dict_list, attack_num)
            # selected_client_state_dict_list = attack_gaussian(selected_client_state_dict_list, attack_num)

            # 防御
            print(f'epoch {epoch}, server robust aggregate {remain_num} client', flush=True)
            selected_client_state_dict_list = agr_krum(selected_client_state_dict_list, attack_num, multi=remain_num)

        # 选中客户端进行聚合更新
        state_dict_avg = average_state_dict(selected_client_state_dict_list)
        server_model.load_state_dict(state_dict_avg)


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
        local_prox_mu = self.config['local_prox_mu']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取客户端采样个数
        k = self.server_config['client_sample_num']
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
        
        # 保存本轮全局模型，用以计算近端算子
        global_model = copy.deepcopy(model)

        # 本地训练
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
            # 损失函数加上近端项 prox = f_i(w) + μ/2 * ||w - w^t||^2
            prox_loss = 0.0
            for w, w_t in zip(model.parameters(), global_model.parameters()):
                prox_loss += (w - w_t).norm(2) ** 2
            loss += (local_prox_mu / 2) * prox_loss

            loss.backward()
            optimizer.step()

            batch_loss += loss.item()
            batch_num += 1

            # 严格做一次梯度下降
            # break
        
        batch_loss /= batch_num
        print(f'epoch {epoch}, client {index}, train loss: {batch_loss}', flush=True)

        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += batch_loss / k


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        
        # 获取本地模型
        model = self.client_config_list[index]['model']

        server_queue.put({
            'index': index,
            'state_dict': copy.deepcopy(model.state_dict()),
        })
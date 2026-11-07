import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import sum_state_dict, scale_state_dict
from utils.staleness import stale_constant, stale_polynomial, stale_hinge


class FedAsync(FederatedLearning):
    """
    FedAsync框架，SGD + Prox + 本地多次迭代 + 客户端周期激活 + 服务端异步更新
    通过异步更新解决系统异构性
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
                'client_sample_period': int,
                'client_mixing_rate': float,
                'local_epoch_num_list': list,
                'local_train_period_list': list,
                'local_lr': float,
                'local_prox_mu': float,
                'local_batch': int,
            },
    ):
        super(FedAsync, self).__init__(
            name='FedAsync',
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
        super(FedAsync, self).global_init()

        # print(f'local_epoch_num_list: ', self.config['local_epoch_num_list'], flush=True)
        print(f'local_train_period_list: ', self.config['local_train_period_list'], flush=True)


        # 计算每轮通信时，服务器随机抽取客户端的数量
        k = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(k, self.client_num))

        # 初始化所有节点的工作状态
        for client_config in self.client_config_list:
            client_config["triggered"] = False
            client_config["server_state_dict"] = None
            client_config["tau"] = 0


    def train(self):
        # 获取客户端采样个数
        k = self.server_config['client_sample_num']

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 服务端周期性采样激活
            if epoch % self.config['client_sample_period'] == 0:
                self.client_sample_list = np.random.choice([i for i in range(self.client_num)], k, replace=False)
                self.server_dispatch(epoch)
            
            # 选择被激活的客户端
            for client in range(self.client_num):
                # 跳过非工作状态的节点
                if not self.client_config_list[client]['triggered']:
                    continue
                # 跳过非上传轮次的节点
                if epoch != self.client_config_list[client]['tau'] + self.config['local_train_period_list'][client]:
                    continue
                
                # 2 客户端更新
                self.client_update(client, epoch)
                # 3 客户端上传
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
        # 获取模型混合参数
        alpha = self.config['client_mixing_rate']

        # 收集异步客户端的模型参数 (x_new, tau)
        client_upload_data = server_queue.get()
        
        # 计算延迟性权重
        alpha_next = alpha * stale_constant(epoch, client_upload_data['tau'])
        # alpha_next = alpha * stale_polynomial(epoch, client_upload_data['tau'], a=0.5)
        # alpha_next = alpha * stale_hinge(epoch, client_upload_data['tau'], a=10, b=4)

        # 服务端聚合更新
        state_dict_next = sum_state_dict(
            scale_state_dict(1 - alpha_next, server_model.state_dict()), 
            scale_state_dict(alpha_next, client_upload_data['state_dict'])
        )
        server_model.load_state_dict(state_dict_next)


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']

        # 选中客户端分发 (x_t, t)
        for client_index in self.client_sample_list:
            # 工作状态的节点不再重复激活
            if self.client_config_list[client_index]['triggered']:
                continue

            self.client_config_list[client_index]['queue'].put({
                'type': 'active',
                'state_dict': copy.deepcopy(server_model.state_dict()),
                't': epoch,
            })
        print(f'epoch {epoch}, server select client: {self.client_sample_list}', flush=True)

        # 选中客户端获取 (x_t, t)
        for client_index in self.client_sample_list:
            # 工作状态的节点不再重复激活
            if self.client_config_list[client_index]['triggered']:
                continue

            server_active_data = self.client_config_list[client_index]['queue'].get()
            # 切换工作状态
            self.client_config_list[client_index]["triggered"] = True
            self.client_config_list[client_index]["server_state_dict"] = server_active_data['state_dict']
            self.client_config_list[client_index]["tau"] = server_active_data['t']


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """
        
        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num_list'][index]
        local_prox_mu = self.config['local_prox_mu']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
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
        model.load_state_dict(self.client_config_list[index]['server_state_dict'])
        global_model = copy.deepcopy(model)

        # 本地迭代
        for local_epoch in range(local_epoch_num):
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
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取本地模型
        model = self.client_config_list[index]['model']

        # 上传 (x_new, tau)
        server_queue.put({
            'index': index,
            'state_dict': copy.deepcopy(model.state_dict()),
            'tau': self.client_config_list[index]["tau"],
        })

        # 切换待机状态
        self.client_config_list[index]["triggered"] = False
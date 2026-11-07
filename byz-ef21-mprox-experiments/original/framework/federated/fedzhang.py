import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict, sum_state_dict, delta_state_dict, scale_state_dict, grad_state_dict
from utils.proximal import prox_l1, prox_mcp, prox_scad


class FedZhang(FederatedLearning):
    """
    Zhang Jiaojiao 复合联邦学习框架，本地Prox + 服务端Prox + 本地多次迭代 + 控制变量
    
    该算法的通信链路只需传输单变量，但代价是增加了近端算子的冗余计算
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
                'local_epoch_num': int,
                'local_lr': float,
                'server_lr': float,
                'local_batch': int,
                'extend_record': bool,
            },
    ):
        super(FedZhang, self).__init__(
            name='FedZhang',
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
        super(FedZhang, self).global_init()

        # 初始化控制变量 c_i = 0, x_bar = x_i
        for client_config in self.client_config_list:
            client_config["control"] = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config["x_server"] = scale_state_dict(1.0, client_config['model'].state_dict())
        
        # 设置辅助步长变量
        self.config['tilde_lr'] = self.config['local_lr'] * self.config['server_lr'] * self.config['local_epoch_num']

        # 拓展数据跟踪
        if self.config['extend_record']:
            extend_record_data = {
                # 记录训练时间ms
                'epoch_time_cost': [0 for _ in range(self.epoch_num)],
            }
            self.record_data = {**self.record_data, **extend_record_data}


    def train(self):
        start_time = time.time()

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 客户端更新
            for client in range(self.client_num):
                self.client_update(client, epoch)
            
            # 2 客户端上传
            for client in range(self.client_num):
                self.client_upload(client, epoch)

            # 3 服务端聚合分发
            self.server_aggregate(epoch)
            self.server_dispatch(epoch)

            # 拓展数据跟踪
            if self.config['extend_record']:
                time_cost = int((time.time() - start_time) * 1000)
                self.record_data['epoch_time_cost'][epoch] = time_cost
                print(f'epoch {epoch}, train time: {time_cost} ms', flush=True)
            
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
        # 获取辅助步长
        tilde_lr = self.config['tilde_lr']
        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型和对偶变量
        server_model = self.server_config['model']
        server_model.to(self.device)
        server_model.eval()

        # 收集选中客户端的模型参数
        client_state_dict_list = []
        for _ in range(self.client_num):
            client_upload_data = server_queue.get()
            client_state_dict_list.append(client_upload_data['state_dict'])

        # 服务端聚合更新
        z_hat_avg = average_state_dict(client_state_dict_list)

        # 操作 Prox (此步骤与服务端相同，计算量冗余)
        prox = server_model.state_dict()
        prox = prox_l1(prox, gamma=tilde_lr, lamb=0.0001)
        # prox = prox_mcp(prox, gamma=tilde_lr, lamb=0.0001, theta=0.001)
        # prox = prox_scad(prox, gamma=tilde_lr, lamb=0.0001, theta=3.0)

        # 更新全局模型
        x_server = sum_state_dict(
            scale_state_dict(1 - server_lr, prox),
            scale_state_dict(server_lr, z_hat_avg)
        )

        server_model.load_state_dict(x_server)


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']
        # 获取辅助步长
        tilde_lr = self.config['tilde_lr']

        # 1 全局下发
        for client_config in self.client_config_list:
            client_config['queue'].put({
                'type': 'dispatch',
                'state_dict': copy.deepcopy(server_model.state_dict()),
            })

        # 2 客户端接收
        for client_config in self.client_config_list:
            server_dispatch_data = client_config['queue'].get()
            x_server = server_dispatch_data['state_dict']

            # 更新控制变量
            control = client_config['control']
            prox = client_config['x_server_prox']
            grad_avg = client_config['grad_avg']

            control = delta_state_dict(
                scale_state_dict(1 / tilde_lr, delta_state_dict(prox, x_server)), 
                grad_avg
            )

            # 重置本地变量
            client_config['x_server'] = x_server
            client_config['control'] = control


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取辅助步长
        tilde_lr = self.config['tilde_lr']
        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()
        x_server = self.client_config_list[index]['x_server']
        control = self.client_config_list[index]['control']

        # 优化器，一般使用 SGD
        optimizer = optim.SGD(model.parameters(), lr = local_lr)
        # optimizer = optim.Adam(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 1 执行 Prox
        prox = x_server
        prox = prox_l1(prox, gamma=tilde_lr, lamb=0.0001)
        # prox = prox_mcp(prox, gamma=tilde_lr, lamb=0.0001, theta=0.001)
        # prox = prox_scad(prox, gamma=tilde_lr, lamb=0.0001, theta=3.0)
        self.client_config_list[index]['x_server_prox'] = prox

        z_next = copy.deepcopy(prox)
        z_hat = copy.deepcopy(prox)

        # 本地迭代
        local_epoch_loss_list = []
        local_epoch_grad_list = []
        for local_epoch in range(local_epoch_num):
            # 以 z_next 作为起点
            model.load_state_dict(copy.deepcopy(z_next))
            # 获取batch分批训练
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
                break
            
            batch_loss /= batch_num
            local_epoch_loss_list.append(batch_loss)
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)

            # 2 获取梯度
            grad = grad_state_dict(z_next, model.state_dict(), local_lr, step_count)
            local_epoch_grad_list.append(grad)
            
            # 3 梯度下降 + 近端操作
            z_hat = delta_state_dict(z_hat, scale_state_dict(local_lr, sum_state_dict(grad, control)))
            z_next = prox_l1(z_hat, gamma=local_lr * (local_epoch + 1), lamb=0.0001)
            # z_next = prox_mcp(z_hat, gamma=local_lr * (local_epoch + 1), lamb=0.0001, theta=0.001)
            # z_next = prox_scad(z_hat, gamma=local_lr * (local_epoch + 1), lamb=0.0001, theta=3.0)

        # 保存 z_hat 和 grad_avg 便于更新控制变量
        self.client_config_list[index]['z_hat'] = z_hat
        self.client_config_list[index]['grad_avg'] = average_state_dict(local_epoch_grad_list)
    
        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += sum(local_epoch_loss_list) / len(local_epoch_loss_list) / self.client_num


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']

        # 获取 z_hat
        z_hat = self.client_config_list[index]['z_hat']

        server_queue.put({
            'index': index,
            'state_dict': z_hat,
        })

import copy
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict, delta_state_dict, sum_state_dict, scale_state_dict
from utils.proximal import prox_l1, prox_mcp, prox_scad
from utils.dp import dp_gaussian


class FedADMM(FederatedLearning):
    """
    FedADMM框架，本地SGD + 拉格朗日乘子 + 近端惩罚项 + 共识约束 + 本地多次迭代 + 客户端采样聚合

    FedADMM是FedAvg/FedProx的变体，以解决异构性问题，拉格朗日乘子的作用等价于Scaffold中的控制变量

    如果添加全局正则化项 g(x)，server_lr = |S^t|/m，则转换为 FedDR 衍生的 FedADMM 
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
                'server_lr': float,
                'local_epoch_num_list': list,
                'local_lr_list': list,
                'local_prox_rho': float,
                'local_batch': int,
                'server_prox': bool,
                'enable_dp': bool,
                'max_grad_norm': float,
                'extend_record': bool,
            },
    ):
        # 如果开启全局正则化项 g(x)，则要强制调整部分参数
        if config['server_prox']:
            print(f'FedADMM server_prox enabled, set server_lr = |S^t|/m \n', flush=True)
            
            # 服务端步长 = 客户端采样率
            config['server_lr'] = config['client_sample_rate']
        
        super(FedADMM, self).__init__(
            name='FedADMM',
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
        super(FedADMM, self).global_init()

        # 计算每轮通信时，服务器随机抽取客户端的数量
        s = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(s, self.client_num))

        # 初始化原始/对偶变量 w_i = w, y_i = 0
        for client_config in self.client_config_list:
            client_config["w"] = scale_state_dict(1.0, client_config['model'].state_dict())
            client_config["y"] = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config["server_state_dict"] = None
        
        # 拓展数据跟踪
        if self.config['extend_record']:
            extend_record_data = {
                # 记录训练时间ms
                'epoch_time_cost': [0 for _ in range(self.epoch_num)],
            }
            self.record_data = {**self.record_data, **extend_record_data}



    def train(self):
        start_time = time.time()

        # 获取客户端采样个数
        s = self.server_config['client_sample_num']

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 服务端采样激活
            self.client_sample_list = np.random.choice([i for i in range(self.client_num)], s, replace=False)
            self.server_dispatch(epoch)
            
            # 2 客户端更新
            for client in self.client_sample_list:
                self.client_update(client, epoch)

            # 3 客户端上传
            for client in self.client_sample_list:
                self.client_upload(client, epoch)

            # 4 服务端聚合
            self.server_aggregate(epoch)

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
        local_prox_rho = self.config['local_prox_rho']
        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型
        server_model = self.server_config['model']
        server_model.to(self.device)
        server_model.eval()
        # 获取客户端采样个数
        s = self.server_config['client_sample_num']

        # 收集选中客户端的模型参数
        selected_client_state_dict_list = []
        for _ in range(s):
            client_upload_data = server_queue.get()
            selected_client_state_dict_list.append(client_upload_data['state_dict'])

        # 选中客户端进行聚合更新
        delta_state_dict_avg = average_state_dict(selected_client_state_dict_list)
        
        # θ^t+1 = θ^t + η/|S^t| * ΣΔ_i^t
        # η = 1 可获得较快训练速度，η = |S^t|/m 便于处理异构性
        x_next = sum_state_dict(server_model.state_dict(), scale_state_dict(server_lr, delta_state_dict_avg))

        # 可选 prox{g/η(x)}
        if self.config['server_prox']:
            # x_next = prox_l1(x_next, gamma=1 / local_prox_rho, lamb=0.0001)
            # x_next = prox_mcp(x_next, gamma=1 / local_prox_rho, lamb=0.0001, theta=0.001)
            x_next = prox_scad(x_next, gamma=1 / local_prox_rho, lamb=0.0001, theta=3.0)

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

        # 选中客户端获取全局模型参数
        for client_index in self.client_sample_list:
            server_active_data = self.client_config_list[client_index]['queue'].get()
            self.client_config_list[client_index]["server_state_dict"] = server_active_data['state_dict']


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num_list'][index]
        local_lr = self.config['local_lr_list'][index]
        local_prox_rho = self.config['local_prox_rho']
        local_batch = self.config['local_batch']
        # 获取客户端采样个数
        s = self.server_config['client_sample_num']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()
        # 初始化本地变量
        w = self.client_config_list[index]['w']
        y = self.client_config_list[index]['y']
        server_state_dict = self.client_config_list[index]['server_state_dict']
        # 从 w_i^t 开始迭代
        model.load_state_dict(copy.deepcopy(w))

        # 优化器，使用FedADMM定制版本
        optimizer = FedADMMOptimizer(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 对于L1非光滑项，可获取次梯度
        # criterion2 = nn.L1Loss()
        # criterion2.to(self.device)

        # 1 本地迭代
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
                # loss = loss + loss_l1 * 0.0001

                loss.backward()
                # 修剪梯度，防止梯度爆炸
                nn.utils.clip_grad_norm_(model.parameters(), self.config['max_grad_norm'])
                optimizer.step(server_state_dict=server_state_dict, client_dual=y, rho=local_prox_rho)

                batch_loss += loss.item()
                batch_num += 1

                # 严格做一次梯度下降
                break
            
            batch_loss /= batch_num
            local_epoch_loss_list.append(batch_loss)
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)
        
        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += sum(local_epoch_loss_list) / len(local_epoch_loss_list) / s

        # 2 整理原始/对偶变量
        w_next = copy.deepcopy(model.state_dict())
        y_next = sum_state_dict(y, scale_state_dict(local_prox_rho, delta_state_dict(w_next, server_state_dict)))
        
        # 计算 Δ_i^t = (w_i^t+1 + 1/ρ * y_i^t+1) - (w_i^t + 1/ρ * y_i^t)
        self.client_config_list[index]['upload_delta'] = delta_state_dict(
            sum_state_dict(w_next, scale_state_dict(1 / local_prox_rho, y_next)),
            sum_state_dict(w, scale_state_dict(1 / local_prox_rho, y))
        )

        # 3 重置原始/对偶变量
        self.client_config_list[index]['w'] = w_next
        self.client_config_list[index]['y'] = y_next


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']

        # 上传数据
        delta = self.client_config_list[index]['upload_delta']

        # 可选DP操作
        if self.config['enable_dp']:
            # 衰减系数
            R = 1
            delta = dp_gaussian(delta, mean=0, std=0.00001 * (R ** (epoch / 2)))

        server_queue.put({
            'index': index,
            'state_dict': delta,
        })



class FedADMMOptimizer(optim.Optimizer):
    """
    FedADMM 优化器，在SGD基础上添加控制变量
    """

    def __init__(self, params, lr, weight_decay=0):
        defaults = {
            'lr': lr, 
            'weight_decay': weight_decay,
        }
        super().__init__(params, defaults)


    def step(self, server_state_dict, client_dual, rho, closure=None):
        loss = None
        if closure is not None:
            loss = closure
        
        names = list(server_state_dict.keys())

        # BatchNorm: running_mean/std, num_batches_tracked
        names = [name for name in names if "running" not in name]
        names = [name for name in names if "num_batch" not in name]

        t = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                theta = server_state_dict[names[t]]
                y_i = client_dual[names[t]]

                device = p.grad.data.device

                # grad = grad + y_i + ρ * (w_i - θ)
                d_p = p.grad.data + y_i.data.to(device) + (p.data - theta.to(device)) * rho
                # w_i = w_i - lr * grad
                p.data = p.data - d_p.data * group["lr"]
                
                t += 1
        
        return loss
import copy
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict, delta_state_dict, sum_state_dict, scale_state_dict, norm_state_dict
from utils.proximal import prox_l1, prox_mcp, prox_scad
from utils.dp import dp_gaussian


class FedCompM(FederatedLearning):
    """
    FedComp + 动量 + 节点采样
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
                'gamma': float,
                'server_lr': float,
                'local_epoch_num': int,
                'local_lr': float,
                'local_batch': int,
                'enable_dp': bool,
                'max_grad_norm': float,
                'extend_record': bool,
            },
    ):
        super(FedCompM, self).__init__(
            name='FedCompM',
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
        super(FedCompM, self).global_init()

        # 计算每轮通信时，服务器随机抽取客户端的数量
        s = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(s, self.client_num))

        # 初始化控制变量 c_i = 0, Δ_bar = 0
        for client_config in self.client_config_list:
            client_config["control"] = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config['delta_avg'] = scale_state_dict(0.0, client_config['model'].state_dict())

        # 拓展数据跟踪
        if self.config['extend_record']:
            extend_record_data = {
                # 近端梯度
                'prox_gradient': [0.0 for _ in range(self.epoch_num)],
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
            print(f'epoch {epoch}, server select client: {self.client_sample_list}', flush=True)

            # 2 客户端更新
            for client in self.client_sample_list:
                self.client_update(client, epoch)
            
            # 3 客户端上传
            for client in self.client_sample_list:
                self.client_upload(client, epoch)

            # 4 服务端聚合分发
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
        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型
        server_model = self.server_config['model']
        # 获取客户端采样个数
        s = self.server_config['client_sample_num']

        # 1 全局收集模型参数 Δ_i^t+1
        selected_client_state_dict_list = []
        for _ in range(s):
            client_upload_data = server_queue.get()
            selected_client_state_dict_list.append(client_upload_data['state_dict'])

        # 2 服务端 GD + Prox
        delta_state_dict_avg = average_state_dict(selected_client_state_dict_list)
        z_next = delta_state_dict(server_model.state_dict(), scale_state_dict(server_lr, delta_state_dict_avg))
        # z_next = prox_l1(z_next, gamma=server_lr, lamb=0.00001)
        z_next = prox_mcp(z_next, gamma=server_lr, lamb=0.0001, theta=0.001)
        # z_next = prox_scad(z_next, gamma=server_lr, lamb=2.0, theta=3.0)

        # 拓展数据跟踪
        if self.config['extend_record']:
            prox_gradient = scale_state_dict(1 / server_lr, delta_state_dict(server_model.state_dict(), z_next))
            norm = norm_state_dict(prox_gradient, p=2, sqrt=False)
            self.record_data['prox_gradient'][epoch] = norm
            print(f'epoch {epoch}, prox gradient: {norm}', flush=True)

        server_model.load_state_dict(z_next)

        self.server_config['delta_avg'] = delta_state_dict_avg


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']
        delta_avg = self.server_config['delta_avg']

        # 1 选中客户端下发
        for client_index in self.client_sample_list:
            self.client_config_list[client_index]['queue'].put({
                'type': 'dispatch',
                'state_dict': copy.deepcopy(server_model.state_dict()),
                'delta_avg': copy.deepcopy(delta_avg),
            })

        # 2 选中客户端接收
        for client_index in self.client_sample_list:
            client_config = self.client_config_list[client_index]
            server_dispatch_data = client_config['queue'].get()
            server_state_dict = server_dispatch_data['state_dict']
            server_delta_avg = server_dispatch_data['delta_avg']

            # 更新本地模型与控制变量
            model = client_config['model']
            control = client_config['control']
            control_lr = client_config['control_lr']
            delta = client_config['delta']

            # control = sum_state_dict(control, scale_state_dict(control_lr, delta_state_dict(model.state_dict(), server_state_dict)))
            # control = scale_state_dict(control_lr, delta_state_dict(model.state_dict(), server_state_dict))
            control = sum_state_dict(control, delta_state_dict(server_delta_avg, delta))
            model.load_state_dict(server_state_dict)

            # 重置本地变量
            client_config['model'] = model
            client_config['control'] = control
            client_config['delta_avg'] = server_delta_avg


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        gamma = self.config['gamma']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型和控制变量
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()
        control = self.client_config_list[index]['control']
        delta_avg = self.client_config_list[index]['delta_avg']

        # 优化器，使用FedComp定制版本
        optimizer = FedCompOptimizer(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.BCEWithLogitsLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 1 保存初始模型
        self.client_config_list[index]['init_state_dict'] = copy.deepcopy(model.state_dict())

        # 2 本地迭代
        local_epoch_loss_list = []
        step_count = 0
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

                # 01 二分类任务要调整输出格式
                # outputs = outputs.squeeze()
                # labels = labels.to(torch.float32)

                loss = criterion(outputs, labels)
                loss.backward()
                # 修剪梯度，防止梯度爆炸
                nn.utils.clip_grad_norm_(model.parameters(), self.config['max_grad_norm'])
                optimizer.step(client_control=control, server_delta_avg=delta_avg, gamma=gamma)

                batch_loss += loss.item()
                batch_num += 1

                # 记录梯度下降的次数
                # 由于内存限制，我们只能使用 mini-batch-SGD 代替 SGD
                # 因此本地的真实迭代次数 = local_epoch_num * batch_num
                step_count += 1

                # 严格做一次梯度下降
                break
            
            batch_loss /= batch_num
            local_epoch_loss_list.append(batch_loss)
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)

        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += sum(local_epoch_loss_list) / len(local_epoch_loss_list) / self.client_num

        # 3 记录控制变量步长
        self.client_config_list[index]['control_lr'] = 1 / (step_count * local_lr)


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取本地模型
        model = self.client_config_list[index]['model']
        control_lr = self.client_config_list[index]['control_lr']
        init_state_dict = self.client_config_list[index]['init_state_dict']

        # 客户端上传 Δ_i^t = 1/βK * (x_i^t - x_i^t,K)
        delta = scale_state_dict(control_lr, delta_state_dict(init_state_dict, model.state_dict()))
        self.client_config_list[index]['delta'] = delta

        # 可选DP操作
        if self.config['enable_dp']:
            # 衰减系数
            R = 0.9
            delta = dp_gaussian(delta, mean=0, std=0.001 * (R ** (epoch / 2)))

        server_queue.put({
            'index': index,
            'state_dict': delta,
        })




class FedCompOptimizer(optim.Optimizer):
    """
    FedComp 优化器，在SGD基础上添加控制变量
    """

    def __init__(self, params, lr, weight_decay=0):
        defaults = {
            'lr': lr, 
            'weight_decay': weight_decay,
        }
        super().__init__(params, defaults)


    def step(self, client_control, server_delta_avg, gamma, closure=None):
        loss = None
        if closure is not None:
            loss = closure
        
        names = list(client_control.keys())

        # BatchNorm: running_mean/std, num_batches_tracked
        names = [name for name in names if "running" not in name]
        names = [name for name in names if "num_batch" not in name]

        t = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                ci = client_control[names[t]]
                delta = server_delta_avg[names[t]]

                device = p.grad.data.device

                # grad = gamma * (grad + c_i) + (1 - gamma) * delta
                d_p = (p.grad.data + ci.data.to(device)) * gamma +  delta.data.to(device) * (1 - gamma)
                # y_i = y_i - lr * grad
                p.data = p.data - d_p.data * group["lr"]
                
                t += 1
        
        return loss

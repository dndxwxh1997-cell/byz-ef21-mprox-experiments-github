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


class FedCompSkip(FederatedLearning):
    """
    FedCompSkip框架，本地SGD + 服务端Prox + 通信跳过 + 全局模型聚合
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
                'probability': float,
                'local_lr': float,
                'local_batch': int,
                'enable_dp': bool,
                'max_grad_norm': float,
                'extend_record': bool,
            },
    ):
        super(FedCompSkip, self).__init__(
            name='FedCompSkip',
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
        super(FedCompSkip, self).global_init()

        # 初始化通信跳过序列
        self.communication_sequence = self.init_communication_sequence()
        print(f'communication_epoch: {[index for index, item in enumerate(self.communication_sequence) if item == 1]}', flush=True)

        # 初始化控制变量 c_i = 0
        for client_config in self.client_config_list:
            client_config["control"] = scale_state_dict(0.0, client_config['model'].state_dict())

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

        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 判断本轮是否跳过通信
            theta = self.communication_sequence[epoch]
            
            # 2 客户端更新
            for client in range(self.client_num):
                self.client_update(client, epoch)
            
            if theta == 1:
                # 3 客户端上传
                for client in range(self.client_num):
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

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取服务端模型
        server_model = self.server_config['model']
        
        print(f'epoch {epoch}, active communication and global average', flush=True)

        # 1 全局收集模型参数 z_i^t
        client_state_dict_list = []
        for _ in range(self.client_num):
            client_upload_data = server_queue.get()
            client_state_dict_list.append(client_upload_data['state_dict'])

        # 2 服务端取平均
        z_next = average_state_dict(client_state_dict_list)

        server_model.load_state_dict(z_next)


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']
        # 获取本地训练参数
        local_lr = self.config['local_lr']

        # 1 全局下发
        for client_config in self.client_config_list:
            client_config['queue'].put({
                'type': 'dispatch',
                'state_dict': copy.deepcopy(server_model.state_dict()),
            })

        # 2 客户端接收
        for client_config in self.client_config_list:
            server_dispatch_data = client_config['queue'].get()
            server_state_dict = server_dispatch_data['state_dict']

            # 更新本地模型与控制变量
            model = client_config['model']
            control = client_config['control']
            control_lr = client_config['control_lr']
            
            # 更新控制变量
            control = sum_state_dict(control, scale_state_dict(control_lr, delta_state_dict(model.state_dict(), server_state_dict)))
            # 通信轮次的近端操作
            x_next = server_state_dict
            x_next = prox_l1(x_next, gamma=local_lr, lamb=0.00001)
            # x_next = prox_mcp(x_next, gamma=local_lr, lamb=2.0, theta=1.0)
            # x_next = prox_scad(x_next, gamma=local_lr, lamb=2.0, theta=3.0)
            model.load_state_dict(x_next)

            # 重置本地变量
            client_config['model'] = model
            client_config['control'] = control
        
        # 拓展数据跟踪
        if self.config['extend_record']:
            prox_gradient = scale_state_dict(1 / local_lr, delta_state_dict(server_state_dict, x_next))
            norm = norm_state_dict(prox_gradient, p=2, sqrt=False)
            self.record_data['prox_gradient'][epoch] = norm
            print(f'epoch {epoch}, prox gradient: {norm}', flush=True)


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取本地训练参数
        p = self.config['probability']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()
        # 获取初始模型和控制变量
        control = self.client_config_list[index]['control']
        # 判断本轮是否跳过通信
        theta = self.communication_sequence[epoch]

        # 优化器，使用FedCompSkip定制版本
        optimizer = FedCompSkipOptimizer(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 1 本地训练
        step_count = 0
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
            loss.backward()
            # 修剪梯度，防止梯度爆炸
            nn.utils.clip_grad_norm_(model.parameters(), self.config['max_grad_norm'])
            optimizer.step(client_control=control)

            batch_loss += loss.item()
            batch_num += 1

            # 记录梯度下降的次数
            # 由于内存限制，我们只能使用 mini-batch-SGD 代替 SGD
            # 因此本地的真实迭代次数不止一次
            step_count += 1

            # 严格做一次梯度下降
            break
        
        batch_loss /= batch_num
        print(f'epoch {epoch}, client {index}, train loss: {batch_loss}', flush=True)
        
        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += batch_loss / self.client_num

        # 2 记录控制变量步长
        self.client_config_list[index]['control_lr'] = p / (step_count * local_lr)

        # 可选DP操作
        if self.config['enable_dp']:
            x_next = model.state_dict()
            
            # 衰减系数
            R = 0.9
            x_next = dp_gaussian(x_next, mean=0, std=0.001 * (R ** (epoch / 2)))

            model.load_state_dict(x_next)


        # 3 非通信轮次的近端操作
        if theta == 0:
            x_next = model.state_dict()
            x_next = prox_l1(x_next, gamma=local_lr, lamb=0.00001)
            # x_next = prox_mcp(x_next, gamma=local_lr, lamb=2.0, theta=1.0)
            # x_next = prox_scad(x_next, gamma=local_lr, lamb=2.0, theta=3.0)

            model.load_state_dict(x_next)


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取本地模型
        model = self.client_config_list[index]['model']

        # 客户端上传 z_i^t
        server_queue.put({
            'index': index,
            'state_dict': model.state_dict(),
        })


    def init_communication_sequence(self):
        """
        初始化通信跳过序列，以概率p选择是否通信
        """

        sequence = []
        # p应当尽可能小，例如 1/10 1/100 1/300
        p = self.config['probability']

        # 方案1：以概率p选择是否通信
        # for _ in range(self.epoch_num):
        #     if np.random.random() < p:
        #         sequence.append(1)
        #     else:
        #         sequence.append(0)
        
        # 方案2：按照 1/p 的周期生成理想化的通信序列
        t = int(1 / p)
        for i in range(self.epoch_num):
            if (i + 1) % t == 0:
                sequence.append(1)
            else:
                sequence.append(0)
        
        # 为获取全局最新模型，要求最后一个轮次必须通信
        sequence[-1] = 1
        
        return sequence



class FedCompSkipOptimizer(optim.Optimizer):
    """
    FedCompSkip 优化器，和 FedComp 优化器完全相同
    """

    def __init__(self, params, lr, weight_decay=0):
        defaults = {
            'lr': lr, 
            'weight_decay': weight_decay,
        }
        super().__init__(params, defaults)


    def step(self, client_control, closure=None):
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

                device = p.grad.data.device

                # grad = grad + c_i
                d_p = p.grad.data + ci.data.to(device)
                # y_i = y_i - lr * grad
                p.data = p.data - d_p.data * group["lr"]
                
                t += 1
        
        return loss


import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.federated.base import FederatedLearning
from utils.model import average_state_dict, delta_state_dict, sum_state_dict, scale_state_dict
from utils.byzantine import agr_krum, attack_same_value, attack_sign_flipping, attack_gaussian

class Scaffold(FederatedLearning):
    """
    Scaffold框架，SGD + 控制变量 + 本地多次迭代 + 客户端采样聚合
    较好地解决了数据异构性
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
                'local_epoch_num': int,
                'local_lr': float,
                'local_batch': int,
                'max_grad_norm': float,
                'byzantine_attack': bool,
            },
    ):
        super(Scaffold, self).__init__(
            name='Scaffold',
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
        super(Scaffold, self).global_init()

        # 计算每轮通信时，服务器随机抽取客户端的数量
        s = int(self.client_num * self.config['client_sample_rate'])
        self.server_config['client_sample_num'] = max(1, min(s, self.client_num))

        # 初始化控制变量 c = c_i = 0
        self.server_config['control'] = scale_state_dict(0.0, self.server_config['model'].state_dict())
        for client_config in self.client_config_list:
            client_config["control"] = scale_state_dict(0.0, client_config['model'].state_dict())


    def train(self):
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
        server_control = self.server_config['control']
        # 获取客户端采样个数
        s = self.server_config['client_sample_num']

        # 收集选中客户端的模型参数 (Δy_i, Δc_i)
        selected_client_state_dict_list = []
        selected_client_control_list = []
        for _ in range(s):
            client_upload_data = server_queue.get()
            selected_client_state_dict_list.append(client_upload_data['state_dict'])
            selected_client_control_list.append(client_upload_data['control'])

        # 可选拜占庭攻击
        if self.config['byzantine_attack']:
            attack_num = 2
            remain_num = 4
            
            # 攻击
            print(f'epoch {epoch}, byzantine attack {attack_num} client', flush=True)
            selected_client_state_dict_list = attack_same_value(selected_client_state_dict_list, attack_num)
            # selected_client_state_dict_list = attack_sign_flipping(selected_client_state_dict_list, attack_num)
            # selected_client_state_dict_list = attack_gaussian(selected_client_state_dict_list, attack_num)
            selected_client_control_list = attack_same_value(selected_client_control_list, attack_num)
            # selected_client_control_list = attack_sign_flipping(selected_client_control_list, attack_num)
            # selected_client_control_list = attack_gaussian(selected_client_control_list, attack_num)

            # 防御
            print(f'epoch {epoch}, server robust aggregate {remain_num} client', flush=True)
            selected_client_state_dict_list = agr_krum(selected_client_state_dict_list, attack_num, multi=remain_num)
            selected_client_control_list = agr_krum(selected_client_control_list, attack_num, multi=remain_num)


        # 选中客户端进行聚合更新
        delta_state_dict_avg = average_state_dict(selected_client_state_dict_list)
        delta_control_avg = average_state_dict(selected_client_control_list)
        # x = x + lr * Δx 
        # server_lr 应该尽可能接近 1
        server_model.load_state_dict(sum_state_dict(server_model.state_dict(), scale_state_dict(server_lr, delta_state_dict_avg)))
        # c = c + S/N * Δc
        # S == N 时是最理想的情况
        server_control = sum_state_dict(server_control, scale_state_dict(s / self.client_num, delta_control_avg))
        
        # 更新服务端变量
        self.server_config['model'] = server_model
        self.server_config['control'] = server_control


    def server_dispatch(self, epoch):
        """
        服务端分发逻辑
        """

        # 获取服务端模型
        server_model = self.server_config['model']
        server_control = self.server_config['control']

        # 选中客户端分发最新模型参数
        for client_index in self.client_sample_list:
            self.client_config_list[client_index]['queue'].put({
                'type': 'active',
                'state_dict': copy.deepcopy(server_model.state_dict()),
                'control': copy.deepcopy(server_control),
            })
        print(f'epoch {epoch}, server select client: {self.client_sample_list}', flush=True)

        # 选中客户端获取全局模型参数
        for client_index in self.client_sample_list:
            server_active_data = self.client_config_list[client_index]['queue'].get()
            self.client_config_list[client_index]["server_state_dict"] = server_active_data['state_dict']
            self.client_config_list[client_index]["server_control"] = server_active_data['control']


    def client_update(self, index, epoch):
        """
        客户端更新逻辑
        """

        # 获取本地训练参数
        local_epoch_num = self.config['local_epoch_num']
        local_lr = self.config['local_lr']
        local_batch = self.config['local_batch']
        # 获取客户端采样个数
        s = self.server_config['client_sample_num']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地变量和服务端变量
        model = self.client_config_list[index]['model']
        model.to(self.device)
        model.train()
        control = self.client_config_list[index]['control']
        server_state_dict = self.client_config_list[index]['server_state_dict']
        server_control = self.client_config_list[index]['server_control']
        # 从 server_state_dict 开始迭代
        model.load_state_dict(copy.deepcopy(server_state_dict))

        # 优化器，使用Scaffold定制版本
        optimizer = ScaffoldOptimizer(model.parameters(), lr = local_lr)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 1 本地迭代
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
                loss = criterion(outputs, labels)
                loss.backward()
                # 修剪梯度，防止梯度爆炸
                nn.utils.clip_grad_norm_(model.parameters(), self.config['max_grad_norm'])
                optimizer.step(server_control=server_control, client_control=control)

                batch_loss += loss.item()
                batch_num += 1

                # 记录梯度下降的次数
                # 由于内存限制，我们只能使用 mini-batch-SGD 代替 SGD
                # 因此本地的真实迭代次数 = local_epoch_num * batch_num
                step_count += 1

                # 严格做一次梯度下降
                # break
            
            batch_loss /= batch_num
            local_epoch_loss_list.append(batch_loss)
            print(f'epoch {epoch}, client {index}, local epoch {local_epoch}, train loss: {batch_loss}', flush=True)

        # 记录训练损失
        self.record_data['epoch_train_loss'][epoch] += sum(local_epoch_loss_list) / len(local_epoch_loss_list) / s

        # 2 计算 c_i^+，采用方案2
        # 1) c_i^+ = grad
        # 2) c_i^+ = c_i - c + 1/Kη * (x - y_i)
        control_plus = sum_state_dict(
            delta_state_dict(control, server_control), 
            scale_state_dict(1 / (step_count * local_lr), delta_state_dict(server_state_dict, model.state_dict()))
        )

        self.client_config_list[index]['control_plus'] = control_plus


    def client_upload(self, index, epoch):
        """
        客户端上传逻辑，通常在本地更新之后
        """

        # 获取服务器信道
        server_queue = self.server_config['queue']
        # 获取本地变量和服务端变量
        model = self.client_config_list[index]['model']
        control = self.client_config_list[index]['control']
        server_state_dict = self.client_config_list[index]['server_state_dict']
        control_plus = self.client_config_list[index]['control_plus']

        # 上传 (y_i - x, c_i^+ - c_i)
        server_queue.put({
            'index': index,
            'state_dict': delta_state_dict(model.state_dict(), server_state_dict),
            'control': delta_state_dict(control_plus, control),
        })

        # 更新本地控制变量
        self.client_config_list[index]['control'] = control_plus




class ScaffoldOptimizer(optim.Optimizer):
    """
    Scaffold 优化器，在SGD基础上添加控制变量
    """

    def __init__(self, params, lr, weight_decay=0):
        defaults = {
            'lr': lr, 
            'weight_decay': weight_decay,
        }
        super().__init__(params, defaults)


    def step(self, server_control, client_control, closure=None):
        loss = None
        if closure is not None:
            loss = closure
        
        names = list(server_control.keys())

        # BatchNorm: running_mean/std, num_batches_tracked
        names = [name for name in names if "running" not in name]
        names = [name for name in names if "num_batch" not in name]

        t = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                c = server_control[names[t]]
                ci = client_control[names[t]]
                # print(names[t], p.shape, c.shape, ci.shape, flush=True)

                device = p.grad.data.device

                # grad = grad + c - c_i
                d_p = p.grad.data + c.data.to(device) - ci.data.to(device)
                # y_i = y_i - lr * grad
                p.data = p.data - d_p.data * group["lr"]
                
                t += 1
        
        return loss
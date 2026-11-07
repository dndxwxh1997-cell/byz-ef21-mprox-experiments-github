import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from framework.decentralized.base import DecentralizedLearning
from utils.model import average_state_dict, average_state_dict_weight, delta_state_dict, sum_state_dict, scale_state_dict, grad_state_dict, norm_state_dict
from utils.proximal import prox_l1, prox_mcp, prox_scad


class DeFedProxSGTM(DecentralizedLearning):
    """
    DeFedProxSGTM框架，SGD + Prox + GT + Momentum + 定期通信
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
                'communication_period': int,
                'momentum_gamma': float,
                'local_lr_alpha': float,
                'local_lr_beta': float,
                'local_batch': int,
                'extend_record': bool,
            },
    ):
        # 训练轮次需要多一轮
        epoch_num += 1

        super(DeFedProxSGTM, self).__init__(
            name='DeFedProxSGTM',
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
        super(DeFedProxSGTM, self).global_init()

        communication_period = self.config['communication_period']
        print(f'communication active per {communication_period} epoch', flush=True)

        # 初始化节点聚合的权重矩阵
        n = len(self.adjacency_matrix)
        self.weight_matrix = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if self.adjacency_matrix[i][j] == 0:
                    continue
                # weight_matrix[i][j] = 节点i 聚合 邻接节点j 的权重 = 节点样本数量的比重
                self.weight_matrix[i][j] = len(self.client_config_list[j]["dataset"])
            
            # 节点i 聚合时也要包括自己的数据
            self.weight_matrix[i][i] = len(self.client_config_list[i]["dataset"])
            
            # 计算比重，行元素之和 = 1
            self.weight_matrix[i] /= np.sum(self.weight_matrix[i])
        
        # 初始化节点跟踪变量 μ_i = ν_i = y_i = g_i = 0
        for client_config in self.client_config_list:
            client_config["x"]  = scale_state_dict(1.0, client_config['model'].state_dict())
            client_config["mu"] = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config["nu"] = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config["y"]  = scale_state_dict(0.0, client_config['model'].state_dict())
            client_config["g"]  = scale_state_dict(0.0, client_config['model'].state_dict())

        # 拓展数据跟踪
        if self.config['extend_record']:
            extend_record_data = {
                # 一致性误差
                'x_consensus_error': [0.0 for _ in range(self.epoch_num)],
                'y_consensus_error': [0.0 for _ in range(self.epoch_num)],
                'nu_consensus_error': [0.0 for _ in range(self.epoch_num)],
                # 梯度估计误差
                'nu_gradient_error': [0.0 for _ in range(self.epoch_num)],
                # 近端梯度
                'prox_gradient': [0.0 for _ in range(self.epoch_num)],
            }
            self.record_data = {**self.record_data, **extend_record_data}
            print(f'extend record active')


    def train(self):
        # 通信迭代
        for epoch in range(self.epoch_num):
            print(f'epoch {epoch}, train start', flush=True)

            # 1 客户端更新
            for client in range(self.client_num):
                self.client_update(client, epoch)

            # 拓展数据跟踪
            if self.config['extend_record']:
                self.extend_record(epoch)
            
            # 指定周期通信
            if epoch != 0 and epoch % self.config['communication_period'] == 0:
                print(f'epoch {epoch}, communication active')

                # 2 客户端通信
                for client in range(self.client_num):
                    self.client_communicate(client, epoch)

                # 3 客户端聚合
                for client in range(self.client_num):
                    self.client_aggregate(client, epoch)
            
            # 4 轮次测试
            loss, score = self.test()
            self.record_data['epoch_test_loss'][epoch] = loss
            self.record_data['epoch_test_score'][epoch] = score
            print(f'epoch {epoch}, test loss: {loss}, test score: {score}', flush=True)

            print(f'epoch {epoch}, train complete \n', flush=True)


    def client_update(self, index, epoch):
        # 获取本地训练参数
        momentum_gamma = self.config['momentum_gamma']
        local_lr_alpha = self.config['local_lr_alpha']
        local_lr_beta = self.config['local_lr_beta']
        local_batch = self.config['local_batch']
        # 获取本地数据集
        dataset = self.client_config_list[index]['dataset']
        # 获取本地模型和跟踪变量
        model = self.client_config_list[index]['model']

        x  = self.client_config_list[index]['x']
        mu = self.client_config_list[index]['mu']
        nu = self.client_config_list[index]['nu']
        y  = self.client_config_list[index]['y']
        g  = self.client_config_list[index]['g']

        # 优化器，一般使用 SGD
        optimizer = optim.SGD(model.parameters(), lr = local_lr_alpha)
        # optimizer = optim.Adam(model.parameters(), lr = local_lr_alpha)
        
        # 求解损失函数，一般使用 CE（分类任务） 或 MSE（回归任务）
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.BCEWithLogitsLoss()
        # criterion = nn.MSELoss()
        criterion.to(self.device)

        # 拓展数据跟踪
        if self.config['extend_record']:
            model.load_state_dict(copy.deepcopy(x))
            model.to(self.device)
            model.train()
            loader = DataLoader(dataset, batch_size=len(dataset), shuffle=True)
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(images)

                # 01 二分类任务要调整输出格式
                # outputs = outputs.squeeze()
                # labels = labels.to(torch.float32)

                loss = criterion(outputs, labels)
                loss.backward()
                # 获取完整梯度 ∇f(x^t)
                true_gradient = copy.deepcopy(model.state_dict())
                for name, param in model.named_parameters():
                    true_gradient[name] = copy.deepcopy(param.grad)
                # 获取近端梯度
                prox_gradient = prox_l1(delta_state_dict(x, scale_state_dict(local_lr_alpha, true_gradient)), gamma=local_lr_alpha, lamb=0.00001)
                # prox_gradient = prox_mcp(delta_state_dict(x, scale_state_dict(local_lr_alpha, true_gradient)), gamma=local_lr_alpha, lamb=2.0, theta=1.0)
                # prox_gradient = prox_scad(delta_state_dict(x, scale_state_dict(local_lr_alpha, true_gradient)), gamma=local_lr_alpha, lamb=2.0, theta=3.0)
                prox_gradient = scale_state_dict(1 / local_lr_alpha, delta_state_dict(x, prox_gradient))

                self.client_config_list[index]['true_gradient'] = true_gradient
                self.client_config_list[index]['prox_gradient'] = prox_gradient


        # 1 计算动量，自主选择 Polysk/Nesterov
        # 1) Polysk: ν_i^t+1 = γ * ν_i^t + (1 − γ) * y_i^t
        nu_next = sum_state_dict(
            scale_state_dict(momentum_gamma, nu), 
            scale_state_dict(1 - momentum_gamma, y)
        )
        mu_next = mu
        # 2) Nesterov: μ_i^t+1 = γ * μ_i^t + (1 − γ) * y_i^t  ν_i^t+1 = γ * μ_i^t+1 + (1 − γ) * y_i^t
        # mu_next = sum_state_dict(
        #     scale_state_dict(momentum_gamma, mu), 
        #     scale_state_dict(1 - momentum_gamma, y)
        # )
        # nu_next = sum_state_dict(
        #     scale_state_dict(momentum_gamma, mu_next), 
        #     scale_state_dict(1 - momentum_gamma, y)
        # )

        # 2 操作 GD + Prox
        # x_next = delta_state_dict(x, scale_state_dict(local_lr_alpha, nu_next))
        x_next = prox_l1(delta_state_dict(x, scale_state_dict(local_lr_alpha, nu_next)), gamma=local_lr_alpha, lamb=0.00001)
        # x_next = prox_mcp(delta_state_dict(x, scale_state_dict(local_lr_alpha, nu_next)), gamma=local_lr_alpha, lamb=2.0, theta=1.0)
        # x_next = prox_scad(delta_state_dict(x, scale_state_dict(local_lr_alpha, nu_next)), gamma=local_lr_alpha, lamb=2.0, theta=3.0)

        # 使用最新的模型以计算梯度
        model.load_state_dict(copy.deepcopy(x_next))
        model.to(self.device)
        model.train()

        # 3 本地迭代，此处只为获得梯度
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

            # 01 二分类任务要调整输出格式
            # outputs = outputs.squeeze()
            # labels = labels.to(torch.float32)
            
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

        # 4 更新本地变量
        g_next = grad_state_dict(x_next, model.state_dict(), local_lr_alpha, step_count)
        y_next = sum_state_dict(y, scale_state_dict(local_lr_beta, delta_state_dict(g_next, g)))
        
        self.client_config_list[index]['x']  = x_next
        self.client_config_list[index]['mu'] = mu_next
        self.client_config_list[index]['nu'] = nu_next
        self.client_config_list[index]['y']  = y_next
        self.client_config_list[index]['g']  = g_next


    def client_communicate(self, index, epoch):
        """
        客户端通信逻辑，通常在本地更新之后
        """

        # 获取本地模型和跟踪变量
        x = self.client_config_list[index]['x']
        y = self.client_config_list[index]['y']

        # 记录邻接节点的模型参数，聚合范围也包括节点自己
        neighbor_index_list = np.nonzero(self.weight_matrix[index])[0]

        for neighbor_index in neighbor_index_list:
            # 发送本地模型到邻接节点
            neighbor_queue = self.client_config_list[neighbor_index]['queue']
            neighbor_queue.put({
                'index': index,
                'x': copy.deepcopy(x),
                'y': copy.deepcopy(y),
            })


    def client_aggregate(self, index, epoch):
        """
        客户端聚合逻辑，通常在数据通信之后
        """

        # 获取客户端信道
        client_queue = self.client_config_list[index]['queue']

        # 记录邻接节点的模型参数，聚合范围也包括节点自己
        neighbor_index_list = np.nonzero(self.weight_matrix[index])[0]
        neighbor_x_list = [None for _ in range(self.client_num)]
        neighbor_y_list = [None for _ in range(self.client_num)]

        # 聚合邻接节点模型
        for _ in range(len(neighbor_index_list)):
            neighbor_upload_data = client_queue.get()
            neighbor_x_list[neighbor_upload_data['index']] = neighbor_upload_data['x']
            neighbor_y_list[neighbor_upload_data['index']] = neighbor_upload_data['y']

        # 更新本地变量
        x_next = average_state_dict_weight(
            [neighbor_x_list[neighbor_index] for neighbor_index in neighbor_index_list], 
            [self.weight_matrix[index][neighbor_index] for neighbor_index in neighbor_index_list]
        )
        y_next = average_state_dict_weight(
            [neighbor_y_list[neighbor_index] for neighbor_index in neighbor_index_list], 
            [self.weight_matrix[index][neighbor_index] for neighbor_index in neighbor_index_list]
        )

        self.client_config_list[index]['x'] = x_next
        self.client_config_list[index]['y'] = y_next


    def extend_record(self, epoch):
        """
        拓展数据跟踪
        """
        
        # ||x_avg - x_i||^2
        client_x_list = [client_config['x'] for client_config in self.client_config_list]
        x_avg = average_state_dict(client_x_list)
        for x_i in client_x_list:
            self.record_data['x_consensus_error'][epoch] += norm_state_dict(delta_state_dict(x_avg, x_i), p=2, sqrt=False)
        print(f'epoch {epoch}, x_consensus_error: ', self.record_data['x_consensus_error'][epoch], flush=True)
        # ||y_avg - y_i||^2
        client_y_list = [client_config['y'] for client_config in self.client_config_list]
        y_avg = average_state_dict(client_y_list)
        for y_i in client_y_list:
            self.record_data['y_consensus_error'][epoch] += norm_state_dict(delta_state_dict(y_avg, y_i), p=2, sqrt=False)
        print(f'epoch {epoch}, y_consensus_error: ', self.record_data['y_consensus_error'][epoch], flush=True)
        
        # ||nu_avg - nu_i||^2
        client_nu_list = [client_config['nu'] for client_config in self.client_config_list]
        nu_avg = average_state_dict(client_nu_list)
        for nu_i in client_nu_list:
            self.record_data['nu_consensus_error'][epoch] += norm_state_dict(delta_state_dict(nu_avg, nu_i), p=2, sqrt=False)
        print(f'epoch {epoch}, nu_consensus_error: ', self.record_data['nu_consensus_error'][epoch], flush=True)
        
        # ||∇f(x^t)_avg - nu^t+1_avg||^2
        client_true_gradient_list = [client_config['true_gradient'] for client_config in self.client_config_list]
        true_gradient_avg = average_state_dict(client_true_gradient_list)
        self.record_data['nu_gradient_error'][epoch] = norm_state_dict(delta_state_dict(true_gradient_avg, nu_avg), p=2, sqrt=False)
        print(f'epoch {epoch}, nu_gradient_error: ', self.record_data['nu_gradient_error'][epoch], flush=True)

        # || 1/α [x_i^t - prox{x_i^t - α∇f(x_i^t)}] ||^2
        client_prox_gradient_list = [client_config['prox_gradient'] for client_config in self.client_config_list]
        for prox_gradient_i in client_prox_gradient_list:
            self.record_data['prox_gradient'][epoch] += norm_state_dict(prox_gradient_i, p=2, sqrt=False)
        print(f'epoch {epoch}, prox_gradient: ', self.record_data['prox_gradient'][epoch], flush=True)
        

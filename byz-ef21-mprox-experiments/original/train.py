import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torchvision import transforms

from framework.federated import FedAvg, FedProx, Scaffold, Scaffnew, FedADMM, FedDR, FedMiD, FedDA, FedZhang, FedComp, FedCompM, FedCompSkip, FedAsync
from framework.federated.ByzEF21MProx import ByzEF21MProx
from framework.decentralized import DSGD, DSGT, DeFedProxSGTM
from model import Linear, ResNet, MLP, CNN
from datasets import MnistDataset, EMnistDataset, FashionMnistDataset, Cifar10Dataset, Cifar100Dataset, IrisDataset, A9aDataset, DiabetesDataset
from utils.dataset import split_iid, split_noniid_dirichlet, split_noniid_unbalanced
from utils.network import undirected_network_ring, undirected_network_star, undirected_network_complete, undirected_network_grid, undirected_network_random
from utils.plot import line_plot


def train_fedavg():
    epoch_num = 100
    client_num = 4

    # dataset = IrisDataset()
    # client_dataset_list = split_iid(dataset, client_num)
    # test_dataset = IrisDataset(train=False)

    # model = Linear(
    #     input_size=4, 
    #     output_size=3,
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    # )

    # dataset = A9aDataset()
    # client_dataset_list = split_iid(dataset, client_num)
    # test_dataset = A9aDataset(train=False)

    # model = Linear(
    #     input_size=123, 
    #     output_size=2,
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    # )

    dataset = MnistDataset(
        ceil=4000,
        transform=transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.view(-1),
        ]),
    )
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_unbalanced(dataset, client_num, floor=None, alpha=1, distribution=[0.20585458, 0.08688307, 0.13260476, 0.57465759])

    test_dataset = MnistDataset(
        train=False, 
        ceil=400,
        transform=transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.view(-1),
        ]),
    )

    model = Linear(
        input_size=28*28, 
        output_size=10,
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    )

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )

    # dataset = EMnistDataset(ceil=2000)
    # # client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    # test_dataset = EMnistDataset(train=False, ceil=100)

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=27, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.75,
        'local_epoch_num': 5,
        'local_lr': 0.01,
        'server_lr': 1.0,
        'local_batch': 100,
        'enable_dp': True,
    }

    fl = FedAvg(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedprox():
    epoch_num = 100
    client_num = 6

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=1000)

    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None,
        # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    )

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 1.0,
        'local_lr': 0.01,
        'local_prox_mu': 0.0001,
        'local_batch': 10,
        'byzantine_attack': True,
    }

    fl = FedProx(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_scaffold():
    epoch_num = 100
    client_num = 6

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=1000)

    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None,
        # model_path=f'',
    )

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 1.0,
        # 服务端步长要接近 1
        'server_lr': 1.0,
        'local_epoch_num': 3,
        'local_lr': 0.01,
        'local_batch': 10,
        'max_grad_norm': 10,
        'byzantine_attack': True,
    }

    fl = Scaffold(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_scaffnew():
    epoch_num = 30
    client_num = 4

    dataset = MnistDataset(ceil=1200)
    # client_dataset_list = split_iid(dataset, client_num)
    client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=300)

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )
    device=torch.device('cpu')
    # device=torch.device('cuda')

    config = {
        # 通信概率要尽可能小，以降低通信成本
        'probability': 0.1,
        'local_lr': 0.01,
        'local_batch': 50,
        'max_grad_norm': 10,
    }

    fl = Scaffnew(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedadmm():
    epoch_num = 200
    client_num = 4

    dataset = MnistDataset(
        ceil=4000,
        transform=transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.view(-1),
        ]),
    )
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)

    test_dataset = MnistDataset(
        train=False, 
        ceil=400,
        transform=transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.view(-1),
        ]),
    )

    model = Linear(
        input_size=28*28, 
        output_size=10,
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    )

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.75,
        # 服务端步长建议取 1 或 |S^t|/m
        'server_lr': 1.0,
        # 本地轮次可根据节点自定义
        'local_epoch_num_list': [5 for i in range(client_num)],
        # 本地步长可根据节点自定义
        'local_lr_list': [0.01 for i in range(client_num)],
        # 惩罚项系数不能过大
        'local_prox_rho': 0.01,
        'local_batch': 100,
        # 开启全局正则化项 g(x)
        'server_prox': False,
        'enable_dp': True,
        'max_grad_norm': 10,
    }

    fl = FedADMM(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_feddr():
    epoch_num = 50
    client_num = 5

    dataset = MnistDataset(ceil=2000)
    # client_dataset_list = split_iid(dataset, client_num)
    client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=200)

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.75,
        # 松弛系数常用 1 或 2
        'relax_alpha': 1.0,
        'prox_eta': 0.01,
        'local_lr': 0.01,
        'local_batch': 100,

    }

    fl = FedDR(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedmid():
    epoch_num = 100
    client_num = 5

    # dataset = IrisDataset()
    # client_dataset_list = split_iid(dataset, client_num)
    # test_dataset = IrisDataset(train=False)

    # model = Linear(
    #     input_size=4, 
    #     output_size=3,
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    # )

    dataset = MnistDataset(ceil=1200)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=200)

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.8,
        'local_epoch_num': 5,
        'local_lr': 0.02,
        'server_lr': 0.5,
        'local_batch': 100,
        'extend_record': False,
    }

    fl = FedMiD(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedda():
    epoch_num = 100
    client_num = 5

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=2000)

    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.8,
        'local_epoch_num': 5,
        'local_lr': 0.02,
        'server_lr': 0.8,
        'local_batch': 100,
        'extend_record': False,
    }

    fl = FedDA(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedzhang():
    epoch_num = 100
    client_num = 5

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=2000)

    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'local_epoch_num': 5,
        'local_lr': 0.02,
        'server_lr': 0.8,
        'local_batch': 100,
        'extend_record': False,
    }

    fl = FedZhang(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedcomp():
    epoch_num = 300
    client_num = 5

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=1000)

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )
    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None,
        # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    )


    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        # 服务端步长要接近 本地步长 * 本次训练次数
        'server_lr': 0.10,
        'local_epoch_num': 5,
        'local_lr': 0.02,
        'local_batch': 100,
        'enable_dp': True,
        'max_grad_norm': 10,
        'extend_record': False,
    }

    fl = FedComp(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedcompm():
    epoch_num = 300
    client_num = 5

    dataset = MnistDataset(ceil=10000)
    # client_dataset_list = split_iid(dataset, client_num)
    client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=0.2)
    test_dataset = MnistDataset(train=False, ceil=1000)

    # model = ResNet(
    #     in_channels=1, 
    #     num_classes=10, 
    #     layer_num=18, 
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    # )
    model = CNN(
        in_channels=1, 
        num_classes=10, 
        model_path=None,
        # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    )


    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.6,
        # 动量范围 (0,1]
        'gamma': 0.2,
        # 服务端步长要接近 本地步长 * 本次训练次数
        'server_lr': 0.10,
        'local_epoch_num': 5,
        'local_lr': 0.02,
        'local_batch': 20,
        'enable_dp': False,
        'max_grad_norm': 10,
        'extend_record': False,
    }

    fl = FedCompM(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedcompskip():
    epoch_num = 200
    client_num = 4

    dataset = MnistDataset(ceil=5000)
    # client_dataset_list = split_iid(dataset, client_num)
    client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=500)

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )
    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'probability': 0.1,
        'local_lr': 0.01,
        'local_batch': 10,
        'max_grad_norm': 10,
        'extend_record': True,
    }

    fl = FedCompSkip(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()


def train_fedasync():
    epoch_num = 50
    client_num = 4

    dataset = MnistDataset(ceil=1200)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=300)

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )
    # device=torch.device('cpu')
    device=torch.device('cuda')

    config = {
        'client_sample_rate': 0.75,
        'local_epoch_num': 10,
        'local_lr': 0.01,
        'local_batch': 50,

        'client_sample_rate': 0.75,
        'client_sample_period': 5,
        'client_mixing_rate': 0.6,
        'local_epoch_num_list': [3 for i in range(client_num)],
        'local_train_period_list': [np.random.randint(0, 5) for i in range(client_num)],
        'local_lr': 0.01,
        'local_prox_mu': 0.0001,
        'local_batch': 50,
    }

    fl = FedAsync(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()




def train_dsgd():
    epoch_num = 10
    client_num = 4
    dataset = MnistDataset(ceil=1200)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=300)

    adjacency_matrix = undirected_network_ring(client_num)
    # adjacency_matrix = undirected_network_star(client_num)
    # adjacency_matrix = undirected_network_complete(client_num)
    # adjacency_matrix = undirected_network_random(client_num, 0.5)
    # adjacency_matrix = np.array([
    #     [0,1,0,0],
    #     [1,0,1,1],
    #     [0,1,0,0],
    #     [0,1,0,0]], np.int32)
    
    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    device=torch.device('cpu')
    # device=torch.device('cuda')

    config={
        'local_lr': 0.01,
        'local_batch': 30,
    }

    dl = DSGD(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        adjacency_matrix=adjacency_matrix,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    dl.start()


def train_dsgt():
    epoch_num = 100
    client_num = 5
    dataset = MnistDataset(ceil=2000)
    # client_dataset_list = split_iid(dataset, client_num)
    client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)
    test_dataset = MnistDataset(train=False, ceil=200)

    adjacency_matrix = undirected_network_ring(client_num)
    # adjacency_matrix = undirected_network_star(client_num)
    # adjacency_matrix = undirected_network_complete(client_num)
    # adjacency_matrix = undirected_network_random(client_num, 0.5)
    # adjacency_matrix = np.array([
    #     [0,1,0,0],
    #     [1,0,1,1],
    #     [0,1,0,0],
    #     [0,1,0,0]], np.int32)
    
    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None
        # model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )

    device=torch.device('cpu')
    # device=torch.device('cuda')

    config={
        'local_lr': 0.01,
        'local_batch': 100,
    }

    dl = DSGT(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        adjacency_matrix=adjacency_matrix,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    dl.start()


def train_defedproxsgtm():
    epoch_num = 100
    client_num = 10

    dataset = MnistDataset(
        ceil=2000, 
        # # 只选择 01 标签执行二分类
        # label_dict={ 0: 3000, 1:3000 },
        # # 使用简单线性模型时，需要将输入图像打平
        # transform=transforms.Compose([
        #     transforms.ToTensor(),
        #     lambda x: x.view(-1),
        # ]),
    )
    client_dataset_list = split_iid(dataset, client_num)
    # client_dataset_list = split_noniid_dirichlet(dataset, client_num, alpha=1)

    test_dataset = MnistDataset(
        train=False,
        ceil=200,
        # # 只选择 01 标签执行二分类
        # label_dict={ 0: 300, 1: 300 },
        # # 使用简单线性模型时，需要将输入图像打平
        # transform=transforms.Compose([
        #     transforms.ToTensor(),
        #     lambda x: x.view(-1),
        # ]),
    )

    # adjacency_matrix = undirected_network_ring(client_num)
    # adjacency_matrix = undirected_network_star(client_num)
    # adjacency_matrix = undirected_network_complete(client_num)
    # adjacency_matrix = undirected_network_grid(2, 5)
    adjacency_matrix = undirected_network_random(client_num, 0.7)
    # adjacency_matrix = np.array([
    #     [0,1,0,0],
    #     [1,0,1,1],
    #     [0,1,0,0],
    #     [0,1,0,0]], np.int32)

    # 打印 W
    W = np.copy(adjacency_matrix)
    W = W / len(W)
    np.fill_diagonal(W, 1 - W.sum(axis=1))
    print(f'W = \n{W} \n')

    
    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=None,
        # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    )
    # model = CNN(
    #     in_channels=1, 
    #     num_classes=10, 
    #     model_path=None,
    #     # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    # )
    # model = MLP(
    #     input_size=28*28, 
    #     output_size=10, 
    #     model_path=None,
    #     # model_path=f'D:/demo/distributed_learning/pretrain/model_20241009_151947.pth',
    # )
    # model = Linear(
    #     input_size=28*28, 
    #     output_size=1,
    #     model_path=None
    #     # model_path=f'D:/demo/distributed_learning/pretrain/iris_linear.pth'
    # )

    # device=torch.device('cpu')
    device=torch.device('cuda')

    config={
        'communication_period': 5,
        # γ 取值 [0,1)
        'momentum_gamma': 0.9,
        # α 是GD步长和prox系数，不能过大
        'local_lr_alpha': 0.01,
        # β 尽量接近 1，以准确追踪梯度
        'local_lr_beta': 1.0,
        'local_batch': 100,
        # 拓展记录数据，可选开启
        'extend_record': False,
    }

    dl = DeFedProxSGTM(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        adjacency_matrix=adjacency_matrix,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    dl.start()

def plot_train_record(record, save_path="curve.png"):
    # record 里通常有这些 key；如果你的项目名字不一样，后面我教你怎么查
    train_loss = np.array(record.get("epoch_train_loss", []), dtype=float)
    test_loss  = np.array(record.get("epoch_test_loss", []), dtype=float)
    test_acc   = np.array(record.get("epoch_test_score", []), dtype=float)

    epochs = np.arange(1, max(len(train_loss), len(test_loss), len(test_acc)) + 1)

    plt.figure()
    if len(train_loss) > 0:
        plt.plot(np.arange(1, len(train_loss)+1), train_loss, label="train_loss")
    if len(test_loss) > 0:
        plt.plot(np.arange(1, len(test_loss)+1), test_loss, label="test_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path.replace(".png", "_loss.png"), dpi=200)
    plt.close()

    if len(test_acc) > 0:
        plt.figure()
        plt.plot(np.arange(1, len(test_acc)+1), test_acc, label="test_acc")
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path.replace(".png", "_acc.png"), dpi=200)
        plt.close()

def train_byz_ef21_mprox(attack: bool, save_name: str):
    epoch_num = 1000
    client_num = 10

    dataset = MnistDataset(ceil=10000)
    client_dataset_list = split_iid(dataset, client_num)
    test_dataset = MnistDataset(train=False, ceil=1000)

    model = CNN(in_channels=1, num_classes=10, model_path=None)
    device = torch.device("cuda")

    config = {
        "batch_size": 10,
        "gamma": 0.01,
        "beta": 0.9,

        "compress_method": "topk",
        "compress_ratio": 0.1,

        "prox_type": "l1",
        "prox_lam": 1e-3,

        "robust_agg": "krum",
        "assumed_byz": 2,
        "krum_multi": 4,

        "byzantine_attack": attack,
        "attack_num": 2,
        "attack_type": "sign_flip",
    }

    fl = ByzEF21MProx(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()

    os.makedirs("runs", exist_ok=True)
    save_path = os.path.join("runs", save_name)

    # 尝试自动找到记录变量
    record = None
    for key in ["train_record", "record", "records", "history", "log", "train_records"]:
        if hasattr(fl, key):
            record = getattr(fl, key)
            print("Saving from fl." + key)
            break

    if record is None:
        # 看看对象到底有什么属性（方便定位）
        print("Available fl attributes:", list(vars(fl).keys()))
        raise AttributeError(f"{type(fl).__name__} has no record attribute to save.")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(fl.record_data, f, ensure_ascii=False, indent=2)

    print("saved:", save_path)


if __name__ == '__main__':
    print('cwd: ', os.getcwd(), flush=True)

    # train_fedavg()
    # train_fedprox()
    # train_scaffold()
    # train_scaffnew()
    # train_fedadmm()
    # train_feddr()
    # train_fedmid()
    # train_fedda()
    # train_fedzhang()
    # train_fedcomp()
    # train_fedcompm()
    # train_fedcompskip()
    # train_fedasync()

    # 先跑无攻击
    train_byz_ef21_mprox(attack=False, save_name="no_attack.json")

    # 再跑有攻击（你现在这套）
    train_byz_ef21_mprox(attack=True, save_name="attack.json")

    # train_dsgd()
    # train_dsgt()
    # train_defedproxsgtm()


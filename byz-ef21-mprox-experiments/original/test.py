import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm 

from model import Linear, ResNet, MLP, CNN
from datasets import IrisDataset, DiabetesDataset, MnistDataset, Cifar10Dataset, FashionMnistDataset
from utils.evaluate import acc, r2
from utils.plot import line_plot, dirichlet_plot, graph_plot, img_plot
from utils.dp import attack_idlg, psnr


def mnist_resnet_test():
    """
    resnet现有模型测试
    """

    dataset = MnistDataset(train=False, ceil=1000)
    test_loader = DataLoader(dataset, batch_size=50, shuffle=False)

    device=torch.device('cpu')
    # device=torch.device('cuda')

    model = ResNet(
        in_channels=1, 
        num_classes=10, 
        layer_num=18, 
        model_path=f'D:/demo/distributed_learning/pretrain/mnist_resnet.pth'
    )
    model.to(device)
    model.eval()

    all_outputs = torch.tensor([])
    all_targets = torch.tensor([])
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            # 获取数据集
            images, labels = images.to(device), labels.to(device)
            # 获取模型的输出
            outputs = model(images)
            max_values, outputs = torch.max(outputs, dim=1)
            # 汇总输出结果
            all_outputs = torch.cat((all_outputs, outputs), dim=0)
            all_targets = torch.cat((all_targets, labels), dim=0)
    
    # 计算评价分数
    score = acc(all_outputs, all_targets, 10)
    print(f'acc of resnet model on mnist dataset: {score}', flush=True)


def train_plot_test():
    """
    训练结果绘图
    """

    # 绘图逻辑
    # 将训练数据存放在此处
    train_data = {
        'epoch_train_loss': [6, 2, 1, 1, 1],
        'epoch_test_loss': [5, 3, 3, 2, 1],
        'epoch_test_score': [1, 2, 3, 4, 5],
    }
    # 设置绘图参数
    line_plot(
        data = [
            {
                # 从训练数据中拿出对应的列表
                'x': [i for i in range(len(train_data['epoch_train_loss']))],
                'y': train_data['epoch_train_loss'],
                'marker': None,
                'color': None,
                'linestyle': None,
                'label': 'epoch_train_loss',
            },
            {
                # 从训练数据中拿出对应的列表
                'x': [i for i in range(len(train_data['epoch_test_score']))],
                'y': train_data['epoch_test_score'],
                'marker': None,
                'color': None,
                'linestyle': None,
                'label': 'epoch_test_score',
            },
        ],
        title = '', 
        xlabel = '', 
        ylabel = '',
        xscale = 'linear',
        # 对于loss，通常设置 yscale = 'log'
        yscale = 'linear',
        fontsize = 12,
        figsize = (8, 5),
        show_legend = True,
        show_grid = True,
        tight_layout = True,
        save_path = r'',
    )


def dirichlet_plot_test():
    """
    数据标签分布绘图
    """

    # 绘制 dirichlet 分布
    distribution = [
        [0.00841893, 0.03224765, 0.03047051, 0.06909126, 0.00986232, 0.0443525 , 0.01028912, 0.0140517 , 0.01783753, 0.02526328, 0.02520905, 0.09751308, 0.02185531, 0.1376904 , 0.03510416, 0.05095019, 0.09244983, 0.22383683, 0.03359565, 0.01991073],
        [0.05420025, 0.01007891, 0.00854527, 0.02230483, 0.03518244, 0.01530283, 0.02776722, 0.15712403, 0.02385373, 0.1077701 , 0.0203552 , 0.03979497, 0.05669542, 0.0113286 , 0.20012807, 0.06527934, 0.10337391, 0.02721887, 0.00846134, 0.00523467],
        [0.01815245, 0.07214291, 0.02855284, 0.14398464, 0.0461442 , 0.10882193, 0.07827232, 0.00213783, 0.07362976, 0.00096603, 0.04063534, 0.02263613, 0.07010396, 0.03556214, 0.02163605, 0.11945493, 0.02667102, 0.01999373, 0.04509997, 0.02540182],
        [0.0580079 , 0.04722675, 0.09977437, 0.13561201, 0.00602731, 0.01759864, 0.00906794, 0.04053954, 0.00256381, 0.10935082, 0.00731466, 0.07539463, 0.16123138, 0.06843559, 0.00472438, 0.01787151, 0.01988148, 0.01509771, 0.00649862, 0.09778095],
        [0.11969427, 0.00508883, 0.13287714, 0.03086252, 0.00253707, 0.05770627, 0.03362267, 0.03742622, 0.01266414, 0.13915289, 0.16742618, 0.01206858, 0.00055922, 0.0126998 , 0.0514025 , 0.04305086, 0.02542201, 0.01172341, 0.05986103, 0.04415437],
        [0.04038076, 0.00043976, 0.00524351, 0.23774093, 0.22731607, 0.03391674, 0.0051854 , 0.02706767, 0.01471599, 0.03805122, 0.12099162, 0.03057182, 0.03836206, 0.01985092, 0.00079726, 0.01927398, 0.05338632, 0.00467094, 0.07272826, 0.00930879],
        [0.03873664, 0.01564943, 0.08367724, 0.11026664, 0.02656499, 0.033095  , 0.01724028, 0.00541351, 0.07533499, 0.00788982, 0.01960646, 0.12924021, 0.00094852, 0.16053861, 0.03491348, 0.00130874, 0.03661376, 0.00433718, 0.14121833, 0.05740617],
        [0.0614922 , 0.01016811, 0.00579608, 0.04312125, 0.01910356, 0.15129022, 0.01023338, 0.00177554, 0.08296829, 0.07332294, 0.06237655, 0.00137156, 0.10268069, 0.02708057, 0.03988811, 0.00963679, 0.17689103, 0.06306504, 0.05217078, 0.00556731],
        [0.0049228 , 0.01777257, 0.0123193 , 0.07660656, 0.03138001, 0.00485513, 0.09191096, 0.03310718, 0.06507349, 0.00592452, 0.03524083, 0.00229255, 0.00501658, 0.097045  , 0.09118933, 0.1623467 , 0.02088574, 0.15521671, 0.01312352, 0.07377051],
        [0.01448047, 0.04348883, 0.01745712, 0.02775102, 0.01395792, 0.03779032, 0.01960664, 0.00631521, 0.15036644, 0.10189688, 0.00383548, 0.01854229, 0.09761365, 0.09678898, 0.01970484, 0.01354465, 0.0384695 , 0.00141643, 0.13806777, 0.13890555]
    ]

    dirichlet_plot(
        distribution = distribution,
        title = '', 
        xlabel = '', 
        ylabel = '',
        fontsize = 12,
        figsize = None,
        show_legend = True,
        show_grid = False,
        tight_layout = True,
        save_path = r'',
    )


def graph_plot_test():
    """
    网络拓扑绘图测试
    """

    graph_plot(10, graph_type='complete')
    graph_plot(10, graph_type='ring')
    graph_plot(10, graph_type='star')
    graph_plot(10, graph_type='path')
    graph_plot(10, graph_type='wheel')
    graph_plot(3, graph_edges=[[0, 1], [1, 2], [2, 0]])


def img_plot_test():
    """
    绘制图片测试
    """

    dataset = MnistDataset(train=True, ceil=100)
    # dataset = Cifar10Dataset(train=True, ceil=100)
    loader = DataLoader(dataset, batch_size=12, shuffle=False)

    # 获取图片
    imgs, titles = [], []
    for images, labels in loader:
        # 图片格式转换
        for image in images:
            # 将图像的通道数排在最后
            imgs.append(image.permute(1, 2, 0).squeeze().numpy())

        # 标签数据转换
        for label in labels:
            # 标签转换为字符串
            titles.append(str(label.item()))

        break

    img_plot(
        imgs=imgs,
        titles=titles,
        nrows=3,
        ncols=4,
        figsize=None,
        fontsize=12,
    )


def idlg_test():
    """
    iDLG攻击测试
    """

    # dataset = MnistDataset(
    #     train=True, 
    #     ceil=100,
    #     transform=transforms.Compose([
    #         transforms.ToTensor(),
    #         lambda x: x.view(-1),
    #     ]),
    # )

    dataset = FashionMnistDataset(
        train=True, 
        ceil=100,
        transform=transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.view(-1),
        ]),
    )

    # 只采样一个样本
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    model = Linear(
        input_size=1*28*28, 
        output_size=10,
        model_path=None
        # model_path=f''
    )

    criterion = nn.CrossEntropyLoss()

    # 噪声标准差    
    std_list = [0, 0.2, 0.8]
    # 攻击次数
    attack_list = [10, 50, 100, 300, 500]

    # 绘图展示
    imgs, titles = [], []

    # for image in images:
    #     imgs.append(image.view(28, 28).numpy())
    # for label in labels:
    #     titles.append(f'{str(label.item())}')

    for images, labels in loader:
        # 计算真实梯度
        outputs = model(images)
        loss = criterion(outputs, labels)
        grad = torch.autograd.grad(loss, model.parameters(), retain_graph=True)

        # 初始化伪造数据
        images_dummy = torch.randn_like(images, dtype=torch.float, requires_grad=True).to(torch.device('cpu'))

        for j in range(len(std_list)):
            # 添加噪声
            grad_noise = tuple(g + torch.normal(0, std_list[j], size=g.shape) for g in grad)

            for k in range(len(attack_list)):
                # 执行多轮攻击
                images_dummy_attack = attack_idlg(
                    model=model,
                    grad=grad_noise,
                    images=images_dummy, 
                    labels=labels,
                    k=attack_list[k],
                    lr=0.02,
                )
                # print(f'iDLG attack with k={k}, PSNR: {psnr(images.numpy(), images_dummy_attack.numpy())}')

                # 存储结果
                for image_dummy in images_dummy_attack:
                    imgs.append(image_dummy.view(28, 28).numpy())
                # 打标签，一般只打印一行
                for label in labels:
                    if j == 0:
                        titles.append(f'k={attack_list[k]}')
                    else:
                        titles.append('')
        
        # 采样一次即可
        break
    
    print(f'label: {labels}')
    
    img_plot(
        imgs=imgs,
        titles=titles,
        nrows=len(std_list),
        ncols=len(attack_list),
        figsize=None,
        fontsize=12,
    )



if __name__ == '__main__':
    print('cwd: ', os.getcwd(), flush=True)

    # mnist_resnet_test()

    # train_plot_test()

    # dirichlet_plot_test()

    # graph_plot_test()

    # img_plot_test()

    idlg_test()

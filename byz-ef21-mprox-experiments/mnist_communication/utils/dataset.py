import numpy as np
import torch
from torch.utils.data import Dataset

class ClientDataset(Dataset):
    """
    客户端数据集，是普通数据集的采样
    """

    def __init__(
            self, 
            dataset,
            sample_index_list,
            gaussian_std: float = 0
        ):
        self.dataset = [dataset[i] for i in sample_index_list]
        self.sample_index_list = sample_index_list

        # 添加高斯噪声，模拟质量异质性
        if gaussian_std == 0:
            return

        dataset_noise = []
        for data in self.dataset:
            # 为样本添加均值为0的高斯噪声，标签不变
            x, y = data[0], data[1]
            noise = torch.randn_like(data[0], dtype=torch.float) * gaussian_std
            dataset_noise.append((x + noise, y))

        self.dataset = dataset_noise
    
    def __getitem__(self, index):
        # 为了兼容 FEMNIST，此处只输出前两项
        return self.dataset[index][0], self.dataset[index][1]

    def __len__(self):
        return len(self.sample_index_list)



def split_iid(dataset, client_num=2):
    """
    划分数据集为 iid 分布

    Args:
        dataset (Dataset): _description_
        client_num (int): _description_

    Returns:
        list[ClientDataset]: 数据集列表
    """

    client_sample_num = int(len(dataset) / client_num)
    all_index_list = [i for i in range(len(dataset))]
    client_dataset_list = [None for i in range(client_num)]

    # 随机抽取指定个数，不同客户端抽取的数据可能重叠
    for i in range(client_num):
        sample_index_list = np.random.choice(all_index_list, client_sample_num, replace=False)
        client_dataset_list[i] = ClientDataset(dataset, sample_index_list)

    return client_dataset_list


def split_noniid_dirichlet(dataset, client_num=2, alpha=1.0, distribution=None):
    """
    划分数据集为 non-iid 分布，使用 dirichlet 分布实现 label 异构

    Args:
        dataset (Dataset): _description_
        client_num (int): _description_
        alpha (float): dirichlet 分布系数，值越大，越接近于均匀分布
        distribution (ndarray): dirichlet 分布预设，如指定分布则不再随机生成
    
    Returns:
        list[ClientDataset]: 数据集列表
    """

    # 获取所有label下的样本索引
    label_index_dict = {}
    for i in range(len(dataset)):
        label = int(dataset[i][1])
        
        if label in label_index_dict:
            label_index_dict[label].append(i)
        else:
            label_index_dict[label] = [i]
    
    # 获取标签类别数
    class_num = len(label_index_dict)

    # 默认使用预设分布
    label_client_distribution = distribution
    # 没有预设，则随机生成dirichlet分布，每个标签对应一行分布，对应标签在所有客户端上的概率，行求和 = 1
    if label_client_distribution == None:
        label_client_distribution = np.random.dirichlet([alpha] * client_num, class_num)
        # 如果标签不是从0开始，则填充第0行
        if 0 not in label_index_dict.keys():
            label_client_distribution = np.vstack([np.array([0] * client_num), label_client_distribution])

        print(f'you can store the random dirichlet distribution if needed: \n {label_client_distribution} \n')
    
    # 每个客户端划分指定分布的样本
    client_sample_list = [[] for i in range(client_num)]
    for label in label_index_dict.keys():
        # 根据分布将对应标签的样本划分到多个客户端
        label_index_list = label_index_dict[label]
        client_distribution = label_client_distribution[label]
        label_index_list_split = np.split(label_index_list, (np.cumsum(client_distribution)[:-1] * len(label_index_list)).astype(int))
        for i, sample_list in enumerate(label_index_list_split):
            client_sample_list[i] += sample_list.tolist()
    
    # 构造客户端数据集
    client_dataset_list = [None for i in range(client_num)]
    for i, sample_index_list in enumerate(client_sample_list):
        client_dataset_list[i] = ClientDataset(dataset, sample_index_list)
    
    return client_dataset_list


def split_noniid_unbalanced(dataset, client_num=2, floor=1, alpha=1.0, distribution=None):
    """
    划分数据集为 non-iid 分布，使用随机函数实现 quantity 异构

    Args:
        dataset (Dataset): _description_
        client_num (int): _description_
        floor (int | None): 每个客户端的采样下限，值越大，越接近平均采样，floor <= dataset_total / client_num
        alpha (float): dirichlet 分布系数，值越大，越接近于均匀分布
        distribution (ndarray): dirichlet 分布预设，如指定分布则不再随机生成

    Returns:
        list[ClientDataset]: 数据集列表
    """

    all_index_list = [i for i in range(len(dataset))]

    # 生成所有客户端的随机采样数
    sample_num_list = []

    if floor != None:
        # 方案1：设置客户端采样数下限，剩下的随机分配（默认）
        client_sample_bound = floor
        sample_num_list = [client_sample_bound for i in range(client_num)]
        remain_num = len(dataset) - client_sample_bound * client_num
        while remain_num > 0:
            np.random.shuffle(sample_num_list)
            part = np.random.randint(0, remain_num + 1)
            sample_num_list[0] += part
            remain_num -= part
    else:
        # 方案2：使用dirichlet分布分配样本，优先使用预设分布
        sample_client_distribution = distribution
        # 没有预设则随机生成，所有分配比例求和 = 1
        if sample_client_distribution == None:
            sample_client_distribution = np.random.dirichlet([alpha] * client_num, 1)[0]
            print(f'you can store the random dirichlet distribution if needed: \n {sample_client_distribution} \n')
        sample_num_list = [int(len(dataset) * sample_client_distribution[i]) for i in range(client_num)]
    
    # 客户端根据采样数不重复抽取样本
    client_dataset_list = [None for i in range(client_num)]
    for i in range(client_num):
        # 从剩余内容中随机抽取
        sample_index_list = np.random.choice(all_index_list, sample_num_list[i], replace=False)
        client_dataset_list[i] = ClientDataset(dataset, sample_index_list)
        # 删除已经抽取的数据
        all_index_list = list(set(all_index_list) - set(sample_index_list))

    return client_dataset_list


def split_noniid_gaussian(dataset, client_num=2, std=0):
    """
    划分数据集为 non-iid 分布，使用高斯噪声实现 quality 异构

    Args:
        dataset (Dataset): _description_
        client_num (int): _description_
        floor (float): 高斯噪声标准差

    Returns:
        list[ClientDataset]: 数据集列表
    """

    client_sample_num = int(len(dataset) / client_num)
    all_index_list = [i for i in range(len(dataset))]
    client_dataset_list = [None for i in range(client_num)]

    # 随机抽取指定个数，客户端 i 添加噪声 Gau(mean=0, std=sigma*i/n)
    for i in range(client_num):
        sample_index_list = np.random.choice(all_index_list, client_sample_num, replace=False)
        client_dataset_list[i] = ClientDataset(dataset, sample_index_list, gaussian_std=std * (i / client_num))

    return client_dataset_list


def split_noniid_writer(dataset, client_num=2, alpha=1.0, distribution=None):
    """
    划分数据集为 non-iid 分布，使用作者归类实现 feature 异构
    
    请注意，目前该函数仅适用于 FEMNIST

    Args:
        dataset (Dataset): _description_
        client_num (int): _description_
        alpha (float): dirichlet 分布系数，值越大，越接近于均匀分布
        distribution (ndarray): dirichlet 分布预设，如指定分布则不再随机生成

    Returns:
        list[ClientDataset]: 数据集列表
    """

    # 获取所有作者对应的样本索引
    writer_index_dict = {}
    for i in range(len(dataset)):
        writer = dataset[i][2]
        if writer in writer_index_dict:
            writer_index_dict[writer].append(i)
        else:
            writer_index_dict[writer] = [i]
    
    # 获取作者总数，计算每个客户端分配的作者数
    writer_num = len(writer_index_dict)
    sample_client_distribution = distribution
    # 没有预设则随机生成，所有分配比例求和 = 1
    if sample_client_distribution == None:
        sample_client_distribution = np.random.dirichlet([alpha] * client_num, 1)[0]
        print(f'you can store the random dirichlet distribution if needed: \n {sample_client_distribution} \n')
    writer_num_list = [int(writer_num * sample_client_distribution[i]) for i in range(client_num)]

    # 每个客户端划分一定量作者的样本
    client_sample_list = [[] for i in range(client_num)]
    count = 0
    client_index = 0
    for writer in writer_index_dict.keys():
        # 每个客户端依次分配一组作者的样本
        if count >= writer_num_list[client_index]:
            client_index += 1
            count = 0
        # 多余的全部分配给最后一个客户端
        if client_index >= client_num:
            client_index = client_num - 1
        
        client_sample_list[client_index] += writer_index_dict[writer]

        count += 1

    # 构造客户端数据集
    client_dataset_list = [None for i in range(client_num)]
    for i, sample_index_list in enumerate(client_sample_list):
        client_dataset_list[i] = ClientDataset(dataset, sample_index_list)
    
    return client_dataset_list

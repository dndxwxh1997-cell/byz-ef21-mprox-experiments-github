"""
train_noniid_comparison.py
--------------------------
IID vs Non-IID 对比实验：在原有 5 方法 × 3 聚合器 × 4 攻击 框架基础上，
新增数据异质性维度 (Dirichlet α)，系统评估 Non-IID 对拜占庭鲁棒压缩联邦学习的影响。

比较方法:
  1. BR-CSGD        — SGD + RandK + 鲁棒聚合
  2. BR-DIANA        — DIANA + RandK + 鲁棒聚合
  3. Byz-VR-MARINA   — VR-MARINA + RandK + 鲁棒聚合
  4. Byz-EF21-SGDM   — EF21 + Polyak Momentum + TopK
  5. Byz-EF21-MPROX  — EF21 + STORM Momentum + Proximal + TopK

数据划分:
  - IID:          均匀随机划分
  - Dir(1.0):     轻度异质
  - Dir(0.5):     中度异质
  - Dir(0.3):     较强异质
  - Dir(0.1):     极端异质 (每个 client 几乎只有 1-2 个类别)

聚合器: RFA, CWMed, CWTM
攻击:   SF, IPM, LF, ALIE
种子:   3 个种子取平均 ± std

用法:
    # 默认: IID + 3个 Non-IID alpha, MNIST + CNN, 1000 轮
    python train_noniid_comparison.py

    # 只跑指定 alpha 值
    python train_noniid_comparison.py --alphas 0.1 0.5

    # 只跑 IID (不跑 Non-IID)
    python train_noniid_comparison.py --iid_only

    # 只跑 Non-IID (不跑 IID)
    python train_noniid_comparison.py --noniid_only --alphas 0.1 0.3 0.5

    # CIFAR-10 + ResNet
    python train_noniid_comparison.py --dataset cifar10 --model resnet --epochs 300

    # 快速测试
    python train_noniid_comparison.py --quick

    # 只重新画图
    python train_noniid_comparison.py --plot_only
"""

import argparse
import copy
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

# ---- 算法导入 ----
from framework.federated.ByzEF21MProx import ByzEF21MProx
from framework.federated.BR_CSGD import BR_CSGD
from framework.federated.BR_DIANA import BR_DIANA
from framework.federated.ByzVR_MARINA import ByzVR_MARINA
from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM

# ---- 数据集 & 模型 ----
from model import Linear, ResNet, MLP, CNN
from datasets import MnistDataset, FashionMnistDataset, Cifar10Dataset
from utils.dataset import split_iid

# 尝试导入项目自带的 Dirichlet split，若不可用则使用下方自带实现
try:
    from utils.dataset import split_noniid_dirichlet as _project_dirichlet
    _HAS_PROJECT_DIRICHLET = True
except ImportError:
    _HAS_PROJECT_DIRICHLET = False


# =====================================================================
#  Section 1: 向量工具 (用于 server_aggregate override)
# =====================================================================
def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()], dim=0)


def vec_to_params(model: nn.Module, vec: torch.Tensor):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset + n].view_as(p.data))
        offset += n


# =====================================================================
#  Section 2: Dirichlet Non-IID 数据划分 (自带实现)
# =====================================================================

def _extract_targets(dataset):
    """
    从不同类型的 Dataset 中提取标签数组。
    兼容 torchvision 标准数据集、自定义 Dataset 和 Subset。
    """
    if isinstance(dataset, Subset):
        parent_targets = _extract_targets(dataset.dataset)
        return [parent_targets[i] for i in dataset.indices]

    # torchvision 标准属性
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if isinstance(targets, torch.Tensor):
            return targets.tolist()
        return list(targets)

    if hasattr(dataset, "labels"):
        labels = dataset.labels
        if isinstance(labels, torch.Tensor):
            return labels.tolist()
        return list(labels)

    # 自定义 Dataset: 直接遍历取标签
    # (如果数据集支持 __getitem__ 返回 (x, y))
    print("  [警告] 无法直接获取标签属性，将遍历数据集提取标签（可能较慢）...")
    targets = []
    for i in range(len(dataset)):
        _, y = dataset[i]
        if isinstance(y, torch.Tensor):
            targets.append(y.item())
        else:
            targets.append(int(y))
    return targets


def split_noniid_dirichlet(dataset, num_clients, alpha, seed=42, min_samples=2):
    """
    基于 Dirichlet 分布的 Non-IID 数据划分。

    对每个类别 k，采样比例向量 p_k ~ Dir(alpha)，然后按比例将类别 k 的样本
    分配给各个 client。

    参数:
        dataset:      完整训练集
        num_clients:  客户端数量
        alpha:        Dirichlet 浓度参数 (越小越异质)
        seed:         随机种子
        min_samples:  每个 client 保证的最小样本数

    返回:
        list of Dataset (每个 client 的子数据集)
    """
    rng = np.random.RandomState(seed)

    targets = _extract_targets(dataset)
    targets = np.array(targets)
    n_samples = len(targets)
    classes = np.unique(targets)
    num_classes = len(classes)

    # 按类别分组索引
    class_indices = {c: np.where(targets == c)[0] for c in classes}
    for c in classes:
        rng.shuffle(class_indices[c])

    # 为每个 client 分配索引
    client_indices = [[] for _ in range(num_clients)]

    for c in classes:
        idx_c = class_indices[c]
        n_c = len(idx_c)

        # 采样 Dirichlet 比例
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))

        # 将比例转换为整数分配数量
        counts = (proportions * n_c).astype(int)
        # 余数分配给最大比例的 client
        remainder = n_c - counts.sum()
        if remainder > 0:
            top_clients = np.argsort(proportions)[::-1][:remainder]
            for tc in top_clients:
                counts[tc] += 1

        offset = 0
        for i in range(num_clients):
            end = min(offset + counts[i], n_c)
            client_indices[i].extend(idx_c[offset:end].tolist())
            offset = end

    # 确保每个 client 至少有 min_samples 个样本
    # 如果某个 client 样本不足，从样本最多的 client 借调
    for i in range(num_clients):
        while len(client_indices[i]) < min_samples:
            # 找样本最多的 client
            donor = max(range(num_clients),
                        key=lambda j: len(client_indices[j]) if j != i else 0)
            if len(client_indices[donor]) <= min_samples:
                break  # 无法继续借调
            moved = client_indices[donor].pop()
            client_indices[i].append(moved)

    # 生成子数据集
    client_datasets = []
    for i in range(num_clients):
        rng.shuffle(client_indices[i])
        subset = Subset(dataset, client_indices[i])
        client_datasets.append(subset)

    return client_datasets


def print_split_statistics(client_datasets, dataset, num_classes=10, split_name=""):
    """
    打印数据划分统计信息：每个 client 的样本数和类别分布。
    """
    print(f"\n  {'─' * 50}")
    print(f"  数据划分统计: {split_name}")
    print(f"  {'─' * 50}")

    all_targets = _extract_targets(dataset)
    num_clients = len(client_datasets)

    # 构建分布矩阵 (num_clients × num_classes)
    dist_matrix = np.zeros((num_clients, num_classes), dtype=int)
    client_sizes = []

    for i, ds in enumerate(client_datasets):
        if isinstance(ds, Subset):
            indices = ds.indices
            for idx in indices:
                label = all_targets[idx]
                dist_matrix[i][label] += 1
        else:
            targets_i = _extract_targets(ds)
            for label in targets_i:
                dist_matrix[i][label] += 1
        client_sizes.append(dist_matrix[i].sum())

    # 统计摘要
    sizes = np.array(client_sizes)
    print(f"  样本数: mean={sizes.mean():.0f}, std={sizes.std():.0f}, "
          f"min={sizes.min()}, max={sizes.max()}")

    # 每个 client 拥有的非零类别数
    classes_per_client = (dist_matrix > 0).sum(axis=1)
    print(f"  类别数/client: mean={classes_per_client.mean():.1f}, "
          f"min={classes_per_client.min()}, max={classes_per_client.max()}")

    # 打印前几个 client 的类别分布
    show_n = min(5, num_clients)
    header = "  Client |  Total | " + " ".join(f"C{c}" for c in range(num_classes))
    print(f"\n{header}")
    print(f"  {'─' * len(header)}")
    for i in range(show_n):
        row = f"  {i:>5d}  | {client_sizes[i]:>5d} | "
        row += " ".join(f"{dist_matrix[i][c]:>2d}" for c in range(num_classes))
        print(row)
    if num_clients > show_n:
        print(f"  ... (共 {num_clients} 个 client)")

    # 计算 JS 散度衡量异质性
    global_dist = dist_matrix.sum(axis=0).astype(float)
    global_dist /= global_dist.sum()
    js_divs = []
    for i in range(num_clients):
        p_i = dist_matrix[i].astype(float)
        if p_i.sum() == 0:
            continue
        p_i /= p_i.sum()
        m = 0.5 * (p_i + global_dist)
        kl_pm = np.sum(p_i * np.log(p_i / m + 1e-12))
        kl_gm = np.sum(global_dist * np.log(global_dist / m + 1e-12))
        js_divs.append(0.5 * (kl_pm + kl_gm))

    if js_divs:
        print(f"\n  JS散度 (vs全局): mean={np.mean(js_divs):.4f}, "
              f"std={np.std(js_divs):.4f}, max={np.max(js_divs):.4f}")
    print(f"  {'─' * 50}\n")

    return dist_matrix


# =====================================================================
#  Section 3: 鲁棒聚合器 (RFA / CWMed / CWTM / Krum / Mean)
# =====================================================================
@torch.no_grad()
def multi_krum_vectors(vec_list, f: int, multi: int = 1) -> torch.Tensor:
    m = len(vec_list)
    G = torch.stack(vec_list, dim=0)
    dist = torch.cdist(G, G, p=2) ** 2
    nb = max(1, m - f - 2)
    scores = []
    for i in range(m):
        vals, _ = torch.topk(dist[i], k=nb + 1, largest=False)
        scores.append(vals[1:].sum())
    scores = torch.stack(scores)
    _, idx = torch.topk(scores, k=min(multi, m), largest=False)
    return G[idx].mean(dim=0)


@torch.no_grad()
def geometric_median_torch(vec_list, max_iter=100, tol=1e-7):
    """RFA — 几何中位数 (Weiszfeld 迭代)"""
    G = torch.stack(vec_list, dim=0)
    y = G.mean(dim=0)
    for _ in range(max_iter):
        dists = torch.norm(G - y.unsqueeze(0), dim=1, keepdim=True)
        dists = torch.clamp(dists, min=1e-10)
        weights = 1.0 / dists
        y_new = (weights * G).sum(dim=0) / weights.sum()
        if torch.norm(y_new - y) < tol:
            break
        y = y_new
    return y


@torch.no_grad()
def coordinate_wise_median_torch(vec_list):
    """CWMed — 逐坐标中位数"""
    G = torch.stack(vec_list, dim=0)
    return G.median(dim=0).values


@torch.no_grad()
def coordinate_wise_trimmed_mean_torch(vec_list, trim_num=None):
    """CWTM — 逐坐标裁剪均值"""
    G = torch.stack(vec_list, dim=0)
    m = G.shape[0]
    if trim_num is None:
        trim_num = max(1, m // 5)
    trim_num = min(trim_num, m // 2 - 1)
    if trim_num <= 0:
        return G.mean(dim=0)
    sorted_G, _ = torch.sort(G, dim=0)
    trimmed = sorted_G[trim_num: m - trim_num]
    return trimmed.mean(dim=0)


# =====================================================================
#  Section 4: 拜占庭攻击实现 (SF / IPM / LF / ALIE)
# =====================================================================
@torch.no_grad()
def apply_byzantine_attack(recv, msg_key, attack_type, attack_num):
    """对 recv 列表中前 attack_num 个消息施加拜占庭攻击。"""
    if attack_num <= 0 or len(recv) == 0:
        return

    n = len(recv)
    f = min(attack_num, n)
    honest_vecs = [recv[k][msg_key] for k in range(f, n)]

    if attack_type == "sign_flip":
        for k in range(f):
            recv[k][msg_key] = -recv[k][msg_key]

    elif attack_type == "ipm":
        if len(honest_vecs) > 0:
            honest_mean = torch.stack(honest_vecs).mean(dim=0)
            eps = 0.1
            for k in range(f):
                recv[k][msg_key] = -eps * honest_mean
        else:
            for k in range(f):
                recv[k][msg_key] = torch.zeros_like(recv[k][msg_key])

    elif attack_type == "label_flip":
        if len(honest_vecs) > 0:
            honest_mean = torch.stack(honest_vecs).mean(dim=0)
            for k in range(f):
                recv[k][msg_key] = -honest_mean
        else:
            for k in range(f):
                recv[k][msg_key] = torch.zeros_like(recv[k][msg_key])

    elif attack_type == "alie":
        if len(honest_vecs) > 1:
            stacked = torch.stack(honest_vecs)
            mu = stacked.mean(dim=0)
            sigma = stacked.std(dim=0)
            ratio = (n - f - 1) / max(1, n - f)
            ratio = min(max(ratio, 0.5), 0.999)
            z = _approx_inv_norm(ratio)
            for k in range(f):
                recv[k][msg_key] = mu + z * sigma
        else:
            for k in range(f):
                recv[k][msg_key] = -recv[k][msg_key]
    else:
        for k in range(f):
            recv[k][msg_key] = -recv[k][msg_key]


def _approx_inv_norm(p):
    """标准正态分布 Φ^{-1}(p) 的近似"""
    if p <= 0.0:
        return -3.0
    if p >= 1.0:
        return 3.0
    if p < 0.5:
        return -_approx_inv_norm(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


# =====================================================================
#  Section 5: ExtendedRobustMixin — 统一扩展聚合器和攻击
# =====================================================================
class ExtendedRobustMixin:
    """Mixin: 覆盖 _aggregate_F 支持全部聚合器，提供 _apply_attack。"""

    def _aggregate_F(self, g_list):
        agg = self.config.get("robust_agg", "krum")
        if agg == "mean":
            return torch.stack(g_list, dim=0).mean(dim=0)
        if agg == "krum":
            f = int(self.config.get("assumed_byz", 0))
            multi = int(self.config.get("krum_multi", 1))
            return multi_krum_vectors(g_list, f=f, multi=multi)
        if agg == "rfa":
            return geometric_median_torch(g_list)
        if agg == "cwmed":
            return coordinate_wise_median_torch(g_list)
        if agg == "cwtm":
            trim = int(self.config.get("assumed_byz", 2))
            return coordinate_wise_trimmed_mean_torch(g_list, trim_num=trim)
        raise ValueError(f"Unknown robust_agg: {agg}")

    def _apply_attack(self, recv, msg_key="c_vec"):
        if not self.config.get("byzantine_attack", False):
            return
        attack_num = int(self.config.get("attack_num", 0))
        attack_type = self.config.get("attack_type", "sign_flip")
        if attack_num <= 0:
            return
        apply_byzantine_attack(recv, msg_key, attack_type, attack_num)


# =====================================================================
#  Section 6: 五个算法的扩展子类
# =====================================================================

# ---------- 1. BR-CSGD ----------
class BR_CSGD_Ext(ExtendedRobustMixin, BR_CSGD):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "c_vec")
        g_list = [pkg["c_vec"] for pkg in recv]
        g_agg = self._aggregate_F(g_list)
        gamma = float(self.config["gamma"])
        x_t = self.server_config["x_t"]
        x_next = x_t - gamma * g_agg
        vec_to_params(server_model, x_next)


# ---------- 2. BR-DIANA ----------
class BR_DIANA_Ext(ExtendedRobustMixin, BR_DIANA):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "delta_vec")
        delta_list = [pkg["delta_vec"] for pkg in recv]
        delta_agg = self._aggregate_F(delta_list)
        alpha = float(self.config.get("alpha", 0.01))
        server_h = self.server_config["server_h_global"]
        gamma = float(self.config["gamma"])
        x_t = self.server_config["x_t"]
        x_next = x_t - gamma * (server_h + delta_agg)
        self.server_config["server_h_global"] = (server_h + alpha * delta_agg).detach().clone()
        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_h_vec"] = (
                self.client_config_list[idx]["server_h_vec"] + alpha * pkg["delta_vec"]
            ).detach().clone()
        vec_to_params(server_model, x_next)


# ---------- 3. Byz-VR-MARINA ----------
class ByzVR_MARINA_Ext(ExtendedRobustMixin, ByzVR_MARINA):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        x_next = self.server_config["x_next"]
        vec_to_params(server_model, x_next)
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "g_new_vec")
        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_g_vec"] = pkg["g_new_vec"].detach().clone()


# ---------- 4. Byz-EF21-SGDM ----------
class ByzEF21_SGDM_Ext(ExtendedRobustMixin, ByzEF21_SGDM):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        x_next = self.server_config["x_next"]
        vec_to_params(server_model, x_next)
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "c_vec")
        for pkg in recv:
            idx = pkg["index"]
            c_i = pkg["c_vec"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + c_i
            ).detach().clone()


# ---------- 5. Byz-EF21-MPROX ----------
class ByzEF21MProx_Ext(ExtendedRobustMixin, ByzEF21MProx):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        x_next = self.server_config["x_next"]
        vec_to_params(server_model, x_next)
        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "c_vec")
        for pkg in recv:
            idx = pkg["index"]
            c_i = pkg["c_vec"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + c_i
            ).detach().clone()


# =====================================================================
#  Section 7: 攻击 / 聚合器 映射 & 方法注册
# =====================================================================

ATTACK_MAP = {
    "SF":   "sign_flip",
    "IPM":  "ipm",
    "LF":   "label_flip",
    "ALIE": "alie",
}

AGG_MAP = {
    "RFA":   "rfa",
    "CWMed": "cwmed",
    "CWTM":  "cwtm",
}

METHOD_CLASS_MAP = {
    # "BR-CSGD":        BR_CSGD_Ext,
    # "BR-DIANA":        BR_DIANA_Ext,
    # "Byz-VR-MARINA":   ByzVR_MARINA_Ext,
    # "Byz-EF21-SGDM":   ByzEF21_SGDM_Ext,
    "Byz-EF21-MPROX":  ByzEF21MProx_Ext,
}

METHODS = list(METHOD_CLASS_MAP.keys())


# =====================================================================
#  Section 8: 数据集 / 模型 工厂
# =====================================================================

def create_dataset(name, ceil_train, ceil_test):
    """创建训练集和测试集"""
    if name == "mnist":
        ds = MnistDataset(ceil=ceil_train)
        ts = MnistDataset(train=False, ceil=ceil_test)
        info = {"in_channels": 1, "num_classes": 10, "input_size": 28 * 28}
    elif name == "fashion_mnist":
        ds = FashionMnistDataset(ceil=ceil_train)
        ts = FashionMnistDataset(train=False, ceil=ceil_test)
        info = {"in_channels": 1, "num_classes": 10, "input_size": 28 * 28}
    elif name == "cifar10":
        ds = Cifar10Dataset(ceil=ceil_train)
        ts = Cifar10Dataset(train=False, ceil=ceil_test)
        info = {"in_channels": 3, "num_classes": 10, "input_size": 3 * 32 * 32}
    elif name == "mnist_flat":
        ds = MnistDataset(
            ceil=ceil_train,
            transform=transforms.Compose([
                transforms.ToTensor(),
                lambda x: x.view(-1),
            ]))
        ts = MnistDataset(
            train=False, ceil=ceil_test,
            transform=transforms.Compose([
                transforms.ToTensor(),
                lambda x: x.view(-1),
            ]))
        info = {"in_channels": 1, "num_classes": 10, "input_size": 28 * 28}
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return ds, ts, info


def create_model(name, info):
    """创建模型"""
    if name == "cnn":
        return CNN(in_channels=info["in_channels"], num_classes=info["num_classes"],
                   model_path=None)
    elif name == "resnet":
        return ResNet(in_channels=info["in_channels"], num_classes=info["num_classes"],
                      layer_num=18, model_path=None)
    elif name == "mlp":
        return MLP(input_size=info["input_size"], output_size=info["num_classes"],
                   model_path=None)
    elif name == "linear":
        return Linear(input_size=info["input_size"], output_size=info["num_classes"],
                      model_path=None)
    else:
        raise ValueError(f"Unknown model: {name}")


# =====================================================================
#  Section 9: 为每种方法生成 config
# =====================================================================

def make_config(method_name, agg_key, atk_key, batch_size, attack_num):
    """根据方法名和聚合器/攻击类型生成 config dict"""
    agg_val = AGG_MAP[agg_key]
    atk_val = ATTACK_MAP[atk_key]

    base = {
        "batch_size": batch_size,
        "byzantine_attack": True,
        "attack_num": attack_num,
        "attack_type": atk_val,
        "robust_agg": agg_val,
        "assumed_byz": attack_num,
        "prox_lam": 1e-4,
    }

    if method_name == "BR-CSGD":
        base.update({
            "gamma": 0.005,
            "compress_method": "randk",
            "compress_ratio": 0.1,
            "compress_k": None,
            "krum_multi": 4,
        })
    elif method_name == "BR-DIANA":
        base.update({
            "gamma": 0.005,
            "alpha": 0.01,
            "compress_method": "randk",
            "compress_ratio": 0.1,
            "compress_k": None,
            "krum_multi": 4,
        })
    elif method_name == "Byz-VR-MARINA":
        base.update({
            "gamma": 0.005,
            "prob_full": 0.1,
            "compress_method": "randk",
            "compress_ratio": 0.1,
            "compress_k": None,
            "krum_multi": 4,
        })
    elif method_name == "Byz-EF21-SGDM":
        base.update({
            "gamma": 0.01,
            "beta": 0.1,
            "compress_method": "topk",
            "compress_ratio": 0.1,
            "krum_multi": 4,
        })
    elif method_name == "Byz-EF21-MPROX":
        base.update({
            "gamma": 0.01,
            "beta": 0.1,
            "compress_method": "topk",
            "compress_ratio": 0.1,
            "prox_type": "l1",
            "prox_lam": 1e-4,
            "krum_multi": 4,
        })

    return base


# =====================================================================
#  Section 10: 单次训练运行 & 工具函数
# =====================================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def convert_record(data):
    """递归把 numpy 类型转成 Python 原生类型"""
    if isinstance(data, dict):
        return {k: convert_record(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [convert_record(item) for item in data]
    if isinstance(data, (np.integer,)):
        return int(data)
    if isinstance(data, (np.floating,)):
        return float(data)
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, (torch.Tensor,)):
        return data.cpu().numpy().tolist()
    return data


def run_single(method_name, cls, config, epoch_num, client_num,
               client_dataset_list, test_dataset, model, device, seed):
    """运行单次实验，返回 record dict"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_copy = copy.deepcopy(model)

    fl = cls(
        epoch_num=epoch_num,
        client_num=client_num,
        client_dataset_list=client_dataset_list,
        test_dataset=test_dataset,
        model=model_copy,
        model_save_path=None,
        device=device,
        config=config,
    )

    fl.start()

    record = convert_record(fl.record_data)
    return record


# =====================================================================
#  Section 11: 数据划分管理器
# =====================================================================

def build_split_configs(args):
    """
    根据命令行参数生成所有数据划分配置。

    返回:
        list of dict, 每个 dict 包含:
          - "key":   用于结果存储的唯一标识 (如 "IID", "Dir0.3")
          - "label": 显示名称
          - "type":  "iid" 或 "dirichlet"
          - "alpha": Dirichlet 参数 (仅 type=="dirichlet" 时有效)
    """
    splits = []

    if not args.noniid_only:
        splits.append({
            "key":   "IID",
            "label": "IID (均匀划分)",
            "type":  "iid",
            "alpha": None,
        })

    if not args.iid_only:
        for alpha in args.alphas:
            splits.append({
                "key":   f"Dir{alpha}",
                "label": f"Non-IID Dir(α={alpha})",
                "type":  "dirichlet",
                "alpha": alpha,
            })

    return splits


def create_client_datasets(dataset, num_clients, split_config, seed=42):
    """
    根据 split_config 创建 client 数据集列表。

    参数:
        dataset:      完整训练集
        num_clients:  客户端数量
        split_config: build_split_configs 返回的单个 dict
        seed:         随机种子 (保证不同 split 之间可复现)

    返回:
        list of Dataset
    """
    if split_config["type"] == "iid":
        return split_iid(dataset, num_clients)

    alpha = split_config["alpha"]

    # 优先使用项目自带实现
    if _HAS_PROJECT_DIRICHLET:
        try:
            return _project_dirichlet(dataset, num_clients, alpha)
        except Exception as e:
            print(f"  [警告] 项目 split_noniid_dirichlet 失败: {e}，使用内置实现")

    return split_noniid_dirichlet(dataset, num_clients, alpha, seed=seed)


# =====================================================================
#  Section 12: 主实验运行器
# =====================================================================

def run_experiments(args):
    """运行全部实验 (IID + Non-IID 对比)"""
    out = args.out
    os.makedirs(out, exist_ok=True)

    # ---- 确定数据集名 ----
    ds_name = args.dataset
    if args.model in ("linear", "mlp") and ds_name in ("mnist", "fashion_mnist"):
        ds_name = "mnist_flat" if ds_name == "mnist" else ds_name

    # ---- 创建数据集 ----
    print(f"创建数据集: {args.dataset} (ceil_train={args.data_ceil}, ceil_test={args.test_ceil})")
    ds, ts, info = create_dataset(ds_name, args.data_ceil, args.test_ceil)
    print(f"数据集大小: train={len(ds)}, test={len(ts)}, 每个客户端≈{len(ds) // args.clients}")

    # ---- 创建基础模型 ----
    print(f"模型: {args.model}")
    base_model = create_model(args.model, info)
    print(f"模型参数量: {sum(p.numel() for p in base_model.parameters()):,}")

    # ---- 设备 ----
    if args.gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"设备: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"设备: CPU")

    # ---- 数据划分配置 ----
    split_configs = build_split_configs(args)
    print(f"\n数据划分方案: {[s['label'] for s in split_configs]}")

    # ---- 实验配置 ----
    aggregators = ["RFA", "CWMed", "CWTM"]
    attacks = ["SF", "IPM", "LF", "ALIE"]
    seeds = [42, 43, 44]

    exp_config = {
        "dataset": args.dataset,
        "model": args.model,
        "epochs": args.epochs,
        "clients": args.clients,
        "batch_size": args.batch_size,
        "attack_num": args.attack_num,
        "data_ceil": args.data_ceil,
        "test_ceil": args.test_ceil,
        "aggregators": aggregators,
        "attacks": attacks,
        "seeds": seeds,
        "methods": METHODS,
        "splits": [s["key"] for s in split_configs],
        "split_details": {s["key"]: s for s in split_configs},
    }

    total_runs = (len(split_configs) * len(METHODS)
                  * len(aggregators) * len(attacks) * len(seeds))
    print(f"\n实验规模: {len(split_configs)} 划分 × {len(METHODS)} 方法 × "
          f"{len(aggregators)} 聚合器 × {len(attacks)} 攻击 × {len(seeds)} 种子 "
          f"= {total_runs} 次训练")
    print(f"每次训练: {args.epochs} 轮 × {args.clients} 客户端")
    print(f"预计耗时较长，请耐心等待...\n")

    # ---- 尝试加载已有 checkpoint ----
    json_path = os.path.join(out, "noniid_experiment_results.json")
    raw_data = {}
    if os.path.exists(json_path) and not args.force:
        print(f"发现已有结果文件，将跳过已完成的实验: {json_path}")
        with open(json_path, "r") as f:
            old = json.load(f)
        raw_data = old.get("raw_data", {})
    else:
        raw_data = {}

    # ---- 预创建所有数据划分 ----
    # 每个 split 只创建一次，所有 seed/agg/atk/method 共用同一划分
    # (数据划分的随机性由固定 seed=42 控制，与训练 seed 独立)
    print("=" * 60)
    print("  预创建数据划分")
    print("=" * 60)

    split_datasets = {}
    for sc in split_configs:
        print(f"\n  创建: {sc['label']}")
        cds = create_client_datasets(ds, args.clients, sc, seed=42)
        split_datasets[sc["key"]] = cds
        print_split_statistics(cds, ds, num_classes=info["num_classes"],
                               split_name=sc["label"])

    # ---- 运行实验 ----
    done_count = 0

    for sc in split_configs:
        split_key = sc["key"]
        client_dataset_list = split_datasets[split_key]

        if split_key not in raw_data:
            raw_data[split_key] = {}

        print(f"\n{'=' * 60}")
        print(f"  数据划分: {sc['label']}")
        print(f"{'=' * 60}")

        for seed in seeds:
            seed_key = str(seed)
            if seed_key not in raw_data[split_key]:
                raw_data[split_key][seed_key] = {}

            for agg_name in aggregators:
                for atk_name in attacks:
                    combo_key = f"{agg_name}|{atk_name}"

                    if combo_key not in raw_data[split_key][seed_key]:
                        raw_data[split_key][seed_key][combo_key] = {}

                    for method_name in METHODS:
                        done_count += 1

                        # 检查是否已完成
                        if method_name in raw_data[split_key][seed_key][combo_key]:
                            print(f"  [{done_count}/{total_runs}] {split_key} seed={seed} "
                                  f"{agg_name}|{atk_name} {method_name} — 已完成，跳过")
                            continue

                        print(f"  [{done_count}/{total_runs}] {split_key} seed={seed} "
                              f"{agg_name}|{atk_name} {method_name}",
                              end=" ... ", flush=True)

                        cls = METHOD_CLASS_MAP[method_name]
                        config = make_config(method_name, agg_name, atk_name,
                                             args.batch_size, args.attack_num)

                        t0 = time.time()
                        try:
                            record = run_single(
                                method_name, cls, config,
                                args.epochs, args.clients,
                                client_dataset_list, ts,
                                base_model, device, seed)

                            raw_data[split_key][seed_key][combo_key][method_name] = {
                                "train_loss": record.get("epoch_train_loss", []),
                                "test_loss":  record.get("epoch_test_loss", []),
                                "test_acc":   record.get("epoch_test_score", []),
                            }
                            elapsed = time.time() - t0
                            tl = raw_data[split_key][seed_key][combo_key][method_name]["test_loss"]
                            ta = raw_data[split_key][seed_key][combo_key][method_name]["test_acc"]
                            final_loss = tl[-1] if tl else float('nan')
                            final_acc = ta[-1] if ta else float('nan')
                            print(f"done ({elapsed:.0f}s) loss={final_loss:.4f} acc={final_acc:.4f}")

                        except Exception as e:
                            print(f"ERROR: {e}")
                            import traceback
                            traceback.print_exc()
                            continue

                    # 每完成一个组合就保存 checkpoint
                    _save_checkpoint(json_path, exp_config, raw_data)

    # ---- 计算平均值 ----
    avg = _compute_averages(raw_data, METHODS, aggregators, attacks, seeds,
                            [s["key"] for s in split_configs])

    # ---- 最终保存 ----
    save_obj = {
        "config": exp_config,
        "methods": METHODS,
        "raw_data": raw_data,
        "averaged": avg,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)
    print(f"\n[数据已保存: {json_path}]")

    # ---- 打印最终对比摘要 ----
    _print_summary(avg, METHODS, aggregators, attacks, [s["key"] for s in split_configs])

    return save_obj


def _save_checkpoint(json_path, config, raw_data):
    """增量保存 checkpoint"""
    save_obj = {
        "config": config,
        "methods": METHODS,
        "raw_data": raw_data,
        "averaged": {},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)


def _compute_averages(raw_data, methods, aggregators, attacks, seeds, split_keys):
    """对所有 seed 计算均值和标准误，按 split 分组"""
    avg = {}
    for split_key in split_keys:
        avg[split_key] = {}
        split_data = raw_data.get(split_key, {})

        for agg_name in aggregators:
            for atk_name in attacks:
                combo_key = f"{agg_name}|{atk_name}"
                avg[split_key][combo_key] = {}

                for method in methods:
                    runs_tl = []
                    runs_ta = []
                    runs_train = []

                    for seed in seeds:
                        seed_key = str(seed)
                        entry = split_data.get(seed_key, {}).get(combo_key, {}).get(method, {})
                        if entry:
                            runs_tl.append(entry.get("test_loss", []))
                            runs_ta.append(entry.get("test_acc", []))
                            runs_train.append(entry.get("train_loss", []))

                    if not runs_tl:
                        avg[split_key][combo_key][method] = {
                            "test_loss": [], "test_loss_std": [],
                            "test_acc": [], "test_acc_std": [],
                            "train_loss": [], "train_loss_std": [],
                        }
                        continue

                    min_len = min(len(r) for r in runs_tl)
                    tl_arr = np.array([r[:min_len] for r in runs_tl])
                    ta_arr = np.array([r[:min_len] for r in runs_ta])
                    tr_arr = (np.array([r[:min_len] for r in runs_train])
                              if runs_train and runs_train[0] else np.array([[]]))

                    n_seeds = len(runs_tl)

                    avg[split_key][combo_key][method] = {
                        "test_loss":     np.mean(tl_arr, 0).tolist(),
                        "test_loss_std": (np.std(tl_arr, 0) / max(1, np.sqrt(n_seeds))).tolist(),
                        "test_acc":      np.mean(ta_arr, 0).tolist(),
                        "test_acc_std":  (np.std(ta_arr, 0) / max(1, np.sqrt(n_seeds))).tolist(),
                        "train_loss":    np.mean(tr_arr, 0).tolist() if tr_arr.size > 1 else [],
                        "train_loss_std": (np.std(tr_arr, 0) / max(1, np.sqrt(n_seeds))).tolist() if tr_arr.size > 1 else [],
                    }

    return avg


def _print_summary(avg, methods, aggregators, attacks, split_keys):
    """打印最终精度对比表格"""
    print(f"\n{'=' * 80}")
    print("  最终测试精度对比 (最后一轮, 所有 seed 均值)")
    print(f"{'=' * 80}")

    for agg_name in aggregators:
        for atk_name in attacks:
            combo_key = f"{agg_name}|{atk_name}"
            print(f"\n  聚合: {agg_name}  |  攻击: {atk_name}")
            print(f"  {'方法':<20s}", end="")
            for sk in split_keys:
                print(f"  {sk:>10s}", end="")
            print()
            print(f"  {'─' * (20 + 12 * len(split_keys))}")

            for method in methods:
                print(f"  {method:<20s}", end="")
                for sk in split_keys:
                    entry = avg.get(sk, {}).get(combo_key, {}).get(method, {})
                    acc_list = entry.get("test_acc", [])
                    if acc_list:
                        print(f"  {acc_list[-1]:>9.4f}", end="")
                    else:
                        print(f"  {'N/A':>9s}", end="")
                print()

    print(f"\n{'=' * 80}")


# =====================================================================
#  Section 13: 入口
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Byz-EF21-MPROX IID vs Non-IID 对比实验")

    # 数据集 & 模型
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "fashion_mnist", "cifar10"],
                        help="数据集 (默认: mnist)")
    parser.add_argument("--model", type=str, default="cnn",
                        choices=["cnn", "resnet", "mlp", "linear"],
                        help="模型 (默认: cnn)")

    # 实验参数
    parser.add_argument("--epochs", type=int, default=1000,
                        help="训练轮次 (默认: 1000)")
    parser.add_argument("--clients", type=int, default=20,
                        help="客户端数量 (默认: 20)")
    parser.add_argument("--batch_size", type=int, default=10,
                        help="批大小 (默认: 10)")
    parser.add_argument("--attack_num", type=int, default=4,
                        help="拜占庭节点数 (默认: 9)")

    # ---- Non-IID 参数 ----
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[1, 0.5],
                        help="Dirichlet α 值列表 (默认: 0.1 0.3 0.5)")
    parser.add_argument("--iid_only", action="store_true",
                        help="只跑 IID 实验")
    parser.add_argument("--noniid_only", action="store_true",
                        help="只跑 Non-IID 实验 (不跑 IID)")

    # 数据量
    parser.add_argument("--data_ceil", type=int, default=10000,
                        help="训练数据上限 (默认: 10000)")
    parser.add_argument("--test_ceil", type=int, default=1000,
                        help="测试数据上限 (默认: 1000)")

    # 运行选项
    parser.add_argument("--gpu", action="store_true", default=True,
                        help="使用 GPU (默认: True)")
    parser.add_argument("--cpu", action="store_true",
                        help="强制使用 CPU")
    parser.add_argument("--out", type=str, default="runs_noniid",
                        help="输出目录 (默认: runs_noniid)")
    parser.add_argument("--plot_only", action="store_true",
                        help="只画图，跳过训练")
    parser.add_argument("--force", action="store_true",
                        help="强制重新运行，忽略已有 checkpoint")
    parser.add_argument("--quick", action="store_true",
                        help="快速测试模式 (50轮, 少量数据, 2个alpha)")

    args = parser.parse_args()

    if args.cpu:
        args.gpu = False

    if args.quick:
        args.epochs = 50
        args.data_ceil = 2000
        args.test_ceil = 500
        args.alphas = [0.1, 0.5]
        print(">>> 快速测试模式: epochs=50, data=2000, test=500, alphas=[0.1, 0.5]")

    if args.iid_only and args.noniid_only:
        print("错误: --iid_only 和 --noniid_only 不能同时使用")
        sys.exit(1)

    # 按 alpha 值排序 (从大到小，更接近 IID 在前)
    args.alphas = sorted(args.alphas, reverse=True)

    print("=" * 70)
    print("  Byz-EF21-MPROX IID vs Non-IID 对比实验")
    print("=" * 70)
    print(f"  数据集:       {args.dataset}")
    print(f"  模型:         {args.model}")
    print(f"  轮次:         {args.epochs}")
    print(f"  客户端:       {args.clients}")
    print(f"  拜占庭数:     {args.attack_num}")
    if not args.noniid_only:
        print(f"  IID:          是")
    if not args.iid_only:
        print(f"  Non-IID α:    {args.alphas}")
    print(f"  输出目录:     {args.out}")
    print("=" * 70)

    if args.plot_only:
        print("\n>>> 仅绘图模式")
        json_path = os.path.join(args.out, "noniid_experiment_results.json")
        if not os.path.exists(json_path):
            print(f"错误: 找不到 {json_path}，请先运行训练。")
            sys.exit(1)
        print(f"请运行: python plot_noniid_comparison.py --input {json_path}")
        return

    save_obj = run_experiments(args)

    print("\n" + "=" * 70)
    print("全部实验完成！")
    json_path = os.path.join(args.out, "noniid_experiment_results.json")
    print(f"结果文件: {json_path}")
    print(f"画图命令: python plot_noniid_comparison.py --input {json_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()

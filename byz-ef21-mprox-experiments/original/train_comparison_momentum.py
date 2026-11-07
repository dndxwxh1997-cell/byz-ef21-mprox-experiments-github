"""
train_comparison.py
-------------------
Byzantine-Resilient 压缩联邦学习: 无动量 / 单层动量 / 双层动量 三方对比实验。

比较方法 (本版本只运行三个 StoSign 变体做动量消融):
  1. NoMom-StoSign       — 无动量 + 随机符号压缩 (baseline, 直接 sign(g))
  2. SglMom-StoSign      — 单层 STORM 动量 + 随机符号压缩 (只有 v)
  3. DblMom-StoSign      — 双层动量 + 随机符号压缩 (v + u, Algorithm 4.1)

也保留了其他 BR 基线算法 (BR-CSGD / BR-DIANA / ByzVR-MARINA / ByzEF21-*)
的接口代码, 可按需在 METHOD_CLASS_MAP 中启用。

聚合器: RFA (几何中位数), CWMed (坐标中位数), CWTM (裁剪均值)
攻击:   SF (符号翻转), IPM (内积操纵), LF (标签翻转), ALIE (微小偏移)
种子:   3 个种子取平均 ± std

注意: NoMom / SglMom / DblMom-StoSign 都使用简单均值聚合 + sign 更新机制,
      不依赖外部鲁棒聚合器 (RFA/CWMed/CWTM)。在实验中它们对所有聚合器设置
      产生相同结果。

用法:
    # 默认: CIFAR-10 + CNN, 1000 轮, 20 客户端
    python train_comparison.py

    # 快速测试
    python train_comparison.py --quick

    # 只重新画图
    python train_comparison.py --plot_only

    # 自定义输出目录
    python train_comparison.py --out results/exp_ablation
"""

import argparse
import json
import os
import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# ---- 算法导入 ----
from framework.federated.ByzEF21MProx import ByzEF21MProx
from framework.federated.BR_CSGD import BR_CSGD
from framework.federated.BR_DIANA import BR_DIANA
from framework.federated.ByzVR_MARINA import ByzVR_MARINA
from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM
from framework.federated.DoubleMomentumStoSign import DoubleMomentumStoSign   # 双层动量
from framework.federated.SingleMomentumStoSign import SingleMomentumStoSign   # 单层动量
from framework.federated.NoMomentumStoSign import NoMomentumStoSign           # 新增: 无动量

# ---- 数据集 & 模型 ----
from model import Linear, ResNet, MLP, CNN
from datasets import MnistDataset, FashionMnistDataset, Cifar10Dataset
from utils.dataset import split_iid, split_noniid_dirichlet


# =====================================================================
#  Section 1: 向量工具 (用于 server_aggregate override)
# =====================================================================
def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()], dim=0)

def vec_to_params(model: nn.Module, vec: torch.Tensor):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset+n].view_as(p.data))
        offset += n


# =====================================================================
#  Section 2: 鲁棒聚合器 (RFA / CWMed / CWTM / Krum / Mean)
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
#  Section 3: 拜占庭攻击实现 (SF / IPM / LF / ALIE)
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
    """标准正态分布 Φ^{-1}(p) 的近似 (Abramowitz & Stegun)"""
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
#  Section 4: ExtendedRobustMixin — 统一扩展聚合器和攻击
# =====================================================================
class ExtendedRobustMixin:
    """
    Mixin 类: 覆盖 _aggregate_F 以支持全部 5 种聚合器,
    并提供 _apply_attack 方法用于 server_aggregate 的子类 override。
    """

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
#  Section 5: 各算法的扩展子类
# =====================================================================

# ---------- BR-CSGD ----------
class BR_CSGD_Ext(ExtendedRobustMixin, BR_CSGD):
    """BR-CSGD with extended aggregators and attacks"""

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


# ---------- BR-DIANA ----------
class BR_DIANA_Ext(ExtendedRobustMixin, BR_DIANA):
    """BR-DIANA with extended aggregators and attacks"""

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


# ---------- Byz-VR-MARINA ----------
class ByzVR_MARINA_Ext(ExtendedRobustMixin, ByzVR_MARINA):
    """Byz-VR-MARINA with extended aggregators and attacks"""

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


# ---------- Byz-EF21-SGDM ----------
class ByzEF21_SGDM_Ext(ExtendedRobustMixin, ByzEF21_SGDM):
    """Byz-EF21-SGDM with extended aggregators and attacks"""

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


# ---------- Byz-EF21-MPROX ----------
class ByzEF21MProx_Ext(ExtendedRobustMixin, ByzEF21MProx):
    """Byz-EF21-MPROX with extended aggregators and attacks"""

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


# ---------- DblMom-StoSign (双层动量, Algorithm 4.1) ----------
class DblMomStoSign_Ext(DoubleMomentumStoSign):
    """
    DoubleMomentum-StoSign with the same experiment interface.
    使用自身内置的 均值聚合 + sign 更新 机制, 不需要外部聚合器。
    """
    pass


# ---------- SglMom-StoSign (单层 STORM 动量) ----------
class SglMomStoSign_Ext(SingleMomentumStoSign):
    """
    SingleMomentum-StoSign with the same experiment interface.
    只保留 STORM 第一层动量, 去掉 EMA 第二层动量。
    同样使用内置的 均值聚合 + sign 更新 机制。
    """
    pass


# ---------- NoMom-StoSign (无动量, 新增 baseline) ----------
class NoMomStoSign_Ext(NoMomentumStoSign):
    """
    NoMomentum-StoSign with the same experiment interface.
    去掉所有动量项, 直接对随机梯度做 sign 压缩。
    作为动量消融实验的 baseline, 衡量动量的贡献。
    """
    pass


# =====================================================================
#  Section 6: 数据集 / 模型 工厂
# =====================================================================

# 攻击名称映射
ATTACK_MAP = {
    "SF":   "sign_flip",
    "IPM":  "ipm",
    "LF":   "label_flip",
    "ALIE": "alie",
}

# 聚合器名称映射
AGG_MAP = {
    "RFA":  "rfa",
    "CWMed": "cwmed",
    "CWTM": "cwtm",
}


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
#  Section 7: 为每种方法生成 config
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
        "prox_lam": 0.0,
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
            "prox_lam": 1e-3,
            "krum_multi": 4,
        })
    elif method_name == "DblMom-StoSign":
        base.update({
            "gamma": 0.001,
            "beta": 0.1,
            "compress_method": "sign",
        })
    elif method_name == "SglMom-StoSign":
        # 单层 STORM 动量, 与 DblMom-StoSign 使用相同超参数以便公平对比
        base.update({
            "gamma": 0.001,
            "beta": 0.1,
            "compress_method": "sign",
        })
    elif method_name == "NoMom-StoSign":
        # 无动量 baseline, 与上面两个使用相同 γ 便于公平对比
        # beta 参数存在但不使用
        base.update({
            "gamma": 0.001,
            "beta": 0.1,
            "compress_method": "sign",
        })

    return base


# 方法名 → 扩展子类
# 默认启用三个 StoSign 变体做动量消融对比
# 如需加入其他基线, 取消注释即可
METHOD_CLASS_MAP = {
    # "BR-CSGD":          BR_CSGD_Ext,
    # "BR-DIANA":          BR_DIANA_Ext,
    # "Byz-VR-MARINA":     ByzVR_MARINA_Ext,
    # "Byz-EF21-SGDM":     ByzEF21_SGDM_Ext,
    # "Byz-EF21-MPROX":    ByzEF21MProx_Ext,
    "NoMom-StoSign":     NoMomStoSign_Ext,     # 新增: 无动量 baseline
    "SglMom-StoSign":    SglMomStoSign_Ext,    # 单层 STORM 动量
    "DblMom-StoSign":    DblMomStoSign_Ext,    # 双层动量 (v + u)
}

METHODS = list(METHOD_CLASS_MAP.keys())

# 使用内置均值聚合的方法列表 (对不同聚合器结果相同, 可以去重)
SIGN_AGG_METHODS = {"DblMom-StoSign", "SglMom-StoSign", "NoMom-StoSign"}


# =====================================================================
#  Section 8: 单次训练运行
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

    import copy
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
#  Section 9: 主实验运行器
# =====================================================================

def run_experiments(args):
    """运行全部实验"""
    out = args.out
    os.makedirs(out, exist_ok=True)

    # ---- 确定数据集名 ----
    ds_name = args.dataset
    if args.model in ("linear", "mlp") and ds_name in ("mnist", "fashion_mnist"):
        ds_name = "mnist_flat" if ds_name == "mnist" else ds_name

    # ---- 创建数据集 ----
    print(f"创建数据集: {args.dataset} (ceil_train={args.data_ceil}, ceil_test={args.test_ceil})")
    ds, ts, info = create_dataset(ds_name, args.data_ceil, args.test_ceil)
    client_dataset_list = split_iid(ds, args.clients)
    print(f"数据集大小: train={len(ds)}, test={len(ts)}, 每个客户端≈{len(ds)//args.clients}")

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

    # ---- 实验配置 ----
    aggregators = ["RFA"]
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
    }

    total_runs = len(METHODS) * len(aggregators) * len(attacks) * len(seeds)
    print(f"\n实验规模: {len(METHODS)} 方法 × {len(aggregators)} 聚合器 × "
          f"{len(attacks)} 攻击 × {len(seeds)} 种子 = {total_runs} 次训练")
    print(f"每次训练: {args.epochs} 轮 × {args.clients} 客户端")

    # 计算 sign 聚合方法的实际运行次数
    sign_actual = len(SIGN_AGG_METHODS & set(METHODS)) * len(attacks) * len(seeds)
    print(f"注: {', '.join(SIGN_AGG_METHODS & set(METHODS))} 使用内置均值+sign聚合, "
          f"对不同聚合器结果相同, 实际仅需运行 {sign_actual} 次")
    print(f"预计耗时较长，请耐心等待...\n")

    # ---- 尝试加载已有的 checkpoint ----
    json_path = os.path.join(out, "experiment_results.json")
    raw_data = {}
    if os.path.exists(json_path) and not args.force:
        print(f"发现已有结果文件，将跳过已完成的实验: {json_path}")
        with open(json_path, "r") as f:
            old = json.load(f)
        raw_data = old.get("raw_data", {})
    else:
        raw_data = {}

    # ---- 用于 sign 聚合方法的去重缓存: (method, seed, atk) → record ----
    sign_cache = {}

    # ---- 运行实验 ----
    done_count = 0

    for seed in seeds:
        seed_key = str(seed)
        if seed_key not in raw_data:
            raw_data[seed_key] = {}

        for agg_name in aggregators:
            for atk_name in attacks:
                combo_key = f"{agg_name}|{atk_name}"

                if combo_key not in raw_data[seed_key]:
                    raw_data[seed_key][combo_key] = {}

                for method_name in METHODS:
                    done_count += 1

                    # 检查是否已完成
                    if method_name in raw_data[seed_key][combo_key]:
                        print(f"  [{done_count}/{total_runs}] seed={seed} "
                              f"{agg_name}|{atk_name} {method_name} — 已完成，跳过")
                        continue

                    # ---- sign 聚合方法去重优化 ----
                    if method_name in SIGN_AGG_METHODS:
                        cache_key = (method_name, seed, atk_name)
                        if cache_key in sign_cache:
                            raw_data[seed_key][combo_key][method_name] = \
                                sign_cache[cache_key]
                            print(f"  [{done_count}/{total_runs}] seed={seed} "
                                  f"{agg_name}|{atk_name} {method_name} — "
                                  f"复用缓存 (与其他聚合器结果相同)")
                            continue

                    print(f"  [{done_count}/{total_runs}] seed={seed} "
                          f"{agg_name}|{atk_name} {method_name}", end=" ... ", flush=True)

                    cls = METHOD_CLASS_MAP[method_name]
                    config = make_config(method_name, agg_name, atk_name,
                                         args.batch_size, args.attack_num)

                    t0 = time.time()
                    try:
                        record = run_single(
                            method_name, cls, config,
                            args.epochs, args.clients,
                            client_dataset_list, ts, base_model, device, seed)

                        result_entry = {
                            "train_loss": record.get("epoch_train_loss", []),
                            "test_loss":  record.get("epoch_test_loss", []),
                            "test_acc":   record.get("epoch_test_score", []),
                        }
                        raw_data[seed_key][combo_key][method_name] = result_entry

                        # 缓存 sign 聚合方法的结果
                        if method_name in SIGN_AGG_METHODS:
                            sign_cache[(method_name, seed, atk_name)] = result_entry

                        elapsed = time.time() - t0
                        tl = result_entry["test_loss"]
                        ta = result_entry["test_acc"]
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
    avg = _compute_averages(raw_data, METHODS, aggregators, attacks, seeds)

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

    return save_obj


def _save_checkpoint(json_path, config, raw_data):
    """增量保存 checkpoint"""
    save_obj = {
        "config": config,
        "methods": METHODS,
        "raw_data": raw_data,
        "averaged": {},
    }
    with open(json_path, "w") as f:
        json.dump(save_obj, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)


def _compute_averages(raw_data, methods, aggregators, attacks, seeds):
    """对所有 seed 计算均值和标准误"""
    avg = {}
    for agg_name in aggregators:
        for atk_name in attacks:
            combo_key = f"{agg_name}|{atk_name}"
            avg[combo_key] = {}

            for method in methods:
                runs_tl = []
                runs_ta = []
                runs_train = []

                for seed in seeds:
                    seed_key = str(seed)
                    entry = raw_data.get(seed_key, {}).get(combo_key, {}).get(method, {})
                    if entry:
                        runs_tl.append(entry.get("test_loss", []))
                        runs_ta.append(entry.get("test_acc", []))
                        runs_train.append(entry.get("train_loss", []))

                if not runs_tl:
                    avg[combo_key][method] = {
                        "test_loss": [], "test_loss_std": [],
                        "test_acc": [], "test_acc_std": [],
                        "train_loss": [], "train_loss_std": [],
                    }
                    continue

                min_len = min(len(r) for r in runs_tl)
                tl_arr = np.array([r[:min_len] for r in runs_tl])
                ta_arr = np.array([r[:min_len] for r in runs_ta])
                tr_arr = np.array([r[:min_len] for r in runs_train]) if runs_train and runs_train[0] else np.array([[]])

                n_seeds = len(runs_tl)

                avg[combo_key][method] = {
                    "test_loss":     np.mean(tl_arr, 0).tolist(),
                    "test_loss_std": (np.std(tl_arr, 0) / max(1, np.sqrt(n_seeds))).tolist(),
                    "test_acc":      np.mean(ta_arr, 0).tolist(),
                    "test_acc_std":  (np.std(ta_arr, 0) / max(1, np.sqrt(n_seeds))).tolist(),
                    "train_loss":    np.mean(tr_arr, 0).tolist() if tr_arr.size > 1 else [],
                    "train_loss_std": (np.std(tr_arr, 0) / max(1, np.sqrt(n_seeds))).tolist() if tr_arr.size > 1 else [],
                }

    return avg


# =====================================================================
#  Section 10: 入口
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Byzantine-Resilient 联邦学习: 无动量 / 单层动量 / 双层动量 对比实验")

    # 数据集 & 模型
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "fashion_mnist", "cifar10"],
                        help="数据集 (默认: cifar10)")
    parser.add_argument("--model", type=str, default="cnn",
                        choices=["cnn", "resnet", "mlp", "linear"],
                        help="模型 (默认: cnn)")

    # 实验参数
    parser.add_argument("--epochs", type=int, default=1000,
                        help="训练轮次 (默认: 1000)")
    parser.add_argument("--clients", type=int, default=20,
                        help="客户端数量 (默认: 20)")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="批大小 (默认: 16)")
    parser.add_argument("--attack_num", type=int, default=9,
                        help="拜占庭节点数 (默认: 9)")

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
    parser.add_argument("--out", type=str, default="runs",
                        help="输出目录 (默认: runs)")
    parser.add_argument("--plot_only", action="store_true",
                        help="只画图，跳过训练")
    parser.add_argument("--force", action="store_true",
                        help="强制重新运行，忽略已有 checkpoint")
    parser.add_argument("--quick", action="store_true",
                        help="快速测试模式 (50轮, 少量数据)")

    args = parser.parse_args()

    if args.cpu:
        args.gpu = False

    if args.quick:
        args.epochs = 50
        args.data_ceil = 2000
        args.test_ceil = 500
        print(">>> 快速测试模式: epochs=50, data=2000, test=500")

    print("=" * 70)
    print("  Byzantine-Resilient 联邦学习 — 动量消融对比实验")
    print("  (NoMom vs SglMom vs DblMom StoSign)")
    print("=" * 70)
    print(f"  数据集:     {args.dataset}")
    print(f"  模型:       {args.model}")
    print(f"  轮次:       {args.epochs}")
    print(f"  客户端:     {args.clients}")
    print(f"  拜占庭数:   {args.attack_num}")
    print(f"  输出目录:   {args.out}")
    print(f"  方法列表:   {', '.join(METHODS)}")
    print("=" * 70)

    if args.plot_only:
        print("\n>>> 仅绘图模式")
        json_path = os.path.join(args.out, "experiment_results.json")
        if not os.path.exists(json_path):
            print(f"错误: 找不到 {json_path}，请先运行训练。")
            sys.exit(1)
        print(f"请运行: python plot_comparison.py --input {json_path}")
        return

    save_obj = run_experiments(args)

    print("\n" + "=" * 70)
    print("全部实验完成！")
    print(f"结果文件: {os.path.join(args.out, 'experiment_results.json')}")
    print(f"画图命令: python plot_comparison.py --input {os.path.join(args.out, 'experiment_results.json')}")
    print("=" * 70)


if __name__ == "__main__":
    main()

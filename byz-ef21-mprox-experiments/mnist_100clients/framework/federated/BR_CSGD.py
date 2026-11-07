"""
BR-CSGD (Byzantine-Resilient Compressed SGD)

算法流程:
  1. 初始化: x^0
  2. for t = 0, ..., T-1:
     - 服务器广播 x^t 给所有 worker
     - 每个诚实 worker i:
         计算随机梯度 g_i = ∇f_ξi(x^t)
         压缩: c_i = C(g_i)  (RandK 压缩)
         发送 c_i 给服务器
     - 服务器: 鲁棒聚合 g^t = F({c_1, ..., c_n})
     - x^{t+1} = x^t - γ * g^t

特点: 最简单的压缩+鲁棒聚合基线，无动量、无方差缩减。
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from framework.federated.base import FederatedLearning


# --------------------------
# vector helpers
# --------------------------
def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()], dim=0)

def vec_to_params(model: nn.Module, vec: torch.Tensor):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset+n].view_as(p.data))
        offset += n

def grads_to_vec(model: nn.Module) -> torch.Tensor:
    gs = []
    for p in model.parameters():
        if p.grad is None:
            gs.append(torch.zeros_like(p.data).view(-1))
        else:
            gs.append(p.grad.data.view(-1))
    return torch.cat(gs, dim=0)


@torch.no_grad()
def compress_randk(v: torch.Tensor, k: int) -> torch.Tensor:
    """
    RandK 压缩器: 随机选择 k 个坐标，其余置零，乘以 d/k 保证无偏。
    """
    d = v.numel()
    k = min(k, d)
    idx = torch.randperm(d, device=v.device)[:k]
    out = torch.zeros_like(v)
    out[idx] = v[idx] * (d / k)
    return out


@torch.no_grad()
def compress(v: torch.Tensor, method: str = "randk", ratio: float = 0.1,
             k: int = None) -> torch.Tensor:
    """
    C(v) — 支持多种压缩方式
    - none: 不压缩
    - topk: 保留绝对值最大的 ratio 比例
    - randk: 随机选择 k 个坐标 (无偏)
    """
    if method is None or method == "none":
        return v
    if method == "topk":
        kk = max(1, int(v.numel() * ratio))
        _, idx = torch.topk(v.abs(), kk, largest=True, sorted=False)
        out = torch.zeros_like(v)
        out[idx] = v[idx]
        return out
    if method == "randk":
        kk = k if k is not None else max(1, int(v.numel() * ratio))
        return compress_randk(v, kk)
    raise ValueError(f"Unknown compress method: {method}")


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


class BR_CSGD(FederatedLearning):
    """
    Byzantine-Resilient Compressed SGD.

    每轮每个 worker 计算随机梯度并压缩后发送，
    服务器用鲁棒聚合器聚合后更新模型。
    """

    def __init__(
        self,
        epoch_num: int,
        client_num: int,
        client_dataset_list: list,
        test_dataset: Dataset,
        model: nn.Module,
        model_save_path: str = None,
        device: torch.device = torch.device("cpu"),
        config: dict = None,
    ):
        if config is None:
            config = {
                "batch_size": 10,
                "gamma": 0.01,               # 学习率 γ
                "compress_method": "randk",   # 压缩器类型
                "compress_ratio": 0.1,        # 压缩比例 (topk 用)
                "compress_k": None,              # randk 的 k
                "robust_agg": "krum",         # 鲁棒聚合器 F
                "assumed_byz": 2,
                "krum_multi": 4,
                "byzantine_attack": False,
                "attack_num": 2,
                "attack_type": "sign_flip",
            }

        super(BR_CSGD, self).__init__(
            name="BR_CSGD",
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
        super(BR_CSGD, self).global_init()

        server_model = self.server_config["model"]
        server_model.to(self.device)
        d = sum(p.numel() for p in server_model.parameters())
        self.server_config["d"] = d

        # dataloader iter per client
        bs = int(self.config["batch_size"])
        for i in range(self.client_num):
            ds = self.client_config_list[i]["dataset"]
            loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
            self.client_config_list[i]["loader"] = loader
            self.client_config_list[i]["loader_iter"] = iter(loader)

    def _next_batch(self, i: int):
        it = self.client_config_list[i]["loader_iter"]
        loader = self.client_config_list[i]["loader"]
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            self.client_config_list[i]["loader_iter"] = it
            batch = next(it)
        return batch

    def _stoch_grad(self, model, batch):
        model.train()
        model.zero_grad(set_to_none=True)
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)
        out = model(x)
        loss = nn.CrossEntropyLoss()(out, y)
        loss.backward()
        grad_vec = grads_to_vec(model)
        return grad_vec, loss.item()

    def _aggregate_F(self, g_list):
        if self.config.get("robust_agg", "krum") == "mean":
            return torch.stack(g_list, dim=0).mean(dim=0)
        if self.config.get("robust_agg", "krum") == "krum":
            f = int(self.config.get("assumed_byz", 0))
            multi = int(self.config.get("krum_multi", 1))
            return multi_krum_vectors(g_list, f=f, multi=multi)
        raise ValueError(f"Unknown robust_agg: {self.config.get('robust_agg')}")

    # --------------------------
    # main training loop
    # --------------------------
    def train(self):
        T = self.epoch_num
        for t in range(T):
            print(f"round {t}, train start", flush=True)

            # 服务器广播当前模型
            self.server_dispatch(t)

            # 每个 worker 计算梯度并压缩
            for i in range(self.client_num):
                self.client_update(i, t)

            # 上传压缩梯度
            for i in range(self.client_num):
                self.client_upload(i, t)

            # 服务器鲁棒聚合并更新模型
            self.server_aggregate(t)

            # 测试
            loss, score = self.test()
            self.record_data["epoch_test_loss"][t] = loss
            self.record_data["epoch_test_score"][t] = score
            print(f"round {t}, test loss: {loss}, test score: {score}", flush=True)
            print(f"round {t}, train complete\n", flush=True)

    def server_dispatch(self, t: int):
        server_model = self.server_config["model"]
        x_t = params_to_vec(server_model).detach().clone()
        self.server_config["x_t"] = x_t

        for i in range(self.client_num):
            self.client_config_list[i]["queue"].put({
                "type": "active",
                "x_t": x_t,
            })

    def client_update(self, i: int, t: int):
        msg = self.client_config_list[i]["queue"].get()
        assert msg["type"] == "active"
        x_t = msg["x_t"]

        client_model = self.client_config_list[i]["model"]
        client_model.to(self.device)
        vec_to_params(client_model, x_t)

        batch = self._next_batch(i)
        grad_vec, loss_val = self._stoch_grad(client_model, batch)

        # 压缩梯度: c_i = C(g_i)
        c_i = compress(
            grad_vec,
            method=self.config["compress_method"],
            ratio=float(self.config.get("compress_ratio", 0.1)),
            k=self.config.get("compress_k", None),  # randk: 若未显式提供 k，则按 ratio 取比例
        )

        self.client_config_list[i]["c_vec"] = c_i.detach().clone()

        # 记录训练 loss
        self.record_data['epoch_train_loss'][t] += loss_val / self.client_num

    def client_upload(self, i: int, t: int):
        server_queue = self.server_config["queue"]
        server_queue.put({
            "index": i,
            "c_vec": self.client_config_list[i]["c_vec"],
        })

    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)

        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())

        # 拜占庭攻击
        if self.config.get("byzantine_attack", False) and self.config.get("attack_num", 0) > 0:
            attack_num = int(self.config["attack_num"])
            atype = self.config.get("attack_type", "sign_flip")
            for k in range(min(attack_num, len(recv))):
                if atype == "sign_flip":
                    recv[k]["c_vec"] = -recv[k]["c_vec"]
                elif atype == "same_value":
                    recv[k]["c_vec"] = torch.zeros_like(recv[k]["c_vec"])
                elif atype == "gaussian":
                    recv[k]["c_vec"] = torch.randn_like(recv[k]["c_vec"])

        # 鲁棒聚合: g^t = F({c_1, ..., c_n})
        g_list = [pkg["c_vec"] for pkg in recv]
        g_agg = self._aggregate_F(g_list)

        # x^{t+1} = x^t - γ * g^t
        gamma = float(self.config["gamma"])
        x_t = self.server_config["x_t"]
        prox_lam = float(self.config.get("prox_lam", 0.0))
        if prox_lam > 0:
            x_next = x_t - gamma * (g_agg + prox_lam * torch.sign(x_t))
        else:
            x_next = x_t - gamma * g_agg

        vec_to_params(server_model, x_next)

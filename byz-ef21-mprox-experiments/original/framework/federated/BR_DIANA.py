"""
BR-DIANA (Byzantine-Resilient DIANA)

算法流程:
  1. 初始化: x^0, h_i^0 = 0 (每个 worker 的 shift 向量), h^0 = 0 (服务器 shift)
  2. for t = 0, ..., T-1:
     - 服务器广播 x^t 给所有 worker
     - 每个诚实 worker i:
         计算随机梯度 g_i = ∇f_ξi(x^t)
         Δ_i = C(g_i - h_i^t)          (压缩梯度与 shift 的差)
         h_i^{t+1} = h_i^t + α * Δ_i   (本地更新 shift)
         发送 Δ_i 给服务器
     - 服务器:
         鲁棒聚合 Δ = F({Δ_1, ..., Δ_n})
         server_h^{t+1} = server_h^t + α * Δ
         x^{t+1} = x^t - γ * (server_h^t + Δ)

特点: DIANA 通过 shift 向量实现方差缩减的压缩通信，
      比 BR-CSGD 有更好的收敛性。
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
    d = v.numel()
    k = min(k, d)
    idx = torch.randperm(d, device=v.device)[:k]
    out = torch.zeros_like(v)
    out[idx] = v[idx] * (d / k)
    return out


@torch.no_grad()
def compress(v: torch.Tensor, method: str = "randk", ratio: float = 0.1,
             k: int = None) -> torch.Tensor:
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


class BR_DIANA(FederatedLearning):
    """
    Byzantine-Resilient DIANA.

    DIANA 通过维护 shift 向量 h_i 来减小压缩方差：
    每轮压缩的是 (gradient - shift) 而非 gradient 本身，
    shift 逐步逼近真实梯度，压缩误差随之减小。

    客户端和服务器各自维护独立的 h_i 副本，
    拜占庭攻击只影响服务器侧的 shift。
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
                "alpha": 0.01,               # shift 更新步长 α
                "compress_method": "randk",
                "compress_ratio": 0.1,
                "compress_k": None,
                "robust_agg": "krum",
                "assumed_byz": 2,
                "krum_multi": 4,
                "byzantine_attack": False,
                "attack_num": 2,
                "attack_type": "sign_flip",
            }

        super(BR_DIANA, self).__init__(
            name="BR_DIANA",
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
        super(BR_DIANA, self).global_init()

        server_model = self.server_config["model"]
        server_model.to(self.device)
        d = sum(p.numel() for p in server_model.parameters())
        self.server_config["d"] = d

        # 客户端本地 shift h_i 和 服务器侧 shift (分离)
        for i in range(self.client_num):
            self.client_config_list[i]["h_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["server_h_vec"] = torch.zeros(d, device=self.device)

        # 服务器全局 shift
        self.server_config["server_h_global"] = torch.zeros(d, device=self.device)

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

            self.server_dispatch(t)

            for i in range(self.client_num):
                self.client_update(i, t)

            for i in range(self.client_num):
                self.client_upload(i, t)

            self.server_aggregate(t)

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

        h_old = self.client_config_list[i]["h_vec"]
        alpha = float(self.config.get("alpha", 0.01))

        # Δ_i = C(g_i - h_i^t)
        delta_i = compress(
            grad_vec - h_old,
            method=self.config["compress_method"],
            ratio=float(self.config.get("compress_ratio", 0.1)),
            k=self.config.get("compress_k", None),
        )

        # 客户端本地更新 shift: h_i^{t+1} = h_i^t + α * Δ_i
        self.client_config_list[i]["h_vec"] = (h_old + alpha * delta_i).detach().clone()
        self.client_config_list[i]["delta_vec"] = delta_i.detach().clone()

        self.record_data['epoch_train_loss'][t] += loss_val / self.client_num

    def client_upload(self, i: int, t: int):
        server_queue = self.server_config["queue"]
        server_queue.put({
            "index": i,
            "delta_vec": self.client_config_list[i]["delta_vec"],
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
                    recv[k]["delta_vec"] = -recv[k]["delta_vec"]
                elif atype == "same_value":
                    recv[k]["delta_vec"] = torch.zeros_like(recv[k]["delta_vec"])
                elif atype == "gaussian":
                    recv[k]["delta_vec"] = torch.randn_like(recv[k]["delta_vec"])

        # 鲁棒聚合: Δ = F({Δ_1, ..., Δ_n})
        delta_list = [pkg["delta_vec"] for pkg in recv]
        delta_agg = self._aggregate_F(delta_list)

        # 服务器更新 shift 和模型
        alpha = float(self.config.get("alpha", 0.01))
        server_h = self.server_config["server_h_global"]

        # x^{t+1} = x^t - γ * (server_h + Δ)
        gamma = float(self.config["gamma"])
        x_t = self.server_config["x_t"]
        prox_lam = float(self.config.get("prox_lam", 0.0))
        if prox_lam > 0:
            x_next = x_t - gamma * (server_h + delta_agg + prox_lam * torch.sign(x_t))
        else:
            x_next = x_t - gamma * (server_h + delta_agg)

        # server_h^{t+1} = server_h^t + α * Δ
        self.server_config["server_h_global"] = (server_h + alpha * delta_agg).detach().clone()

        # 同时更新服务器侧各 worker 的 shift (用于记录，攻击后的)
        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_h_vec"] = (
                self.client_config_list[idx]["server_h_vec"] + alpha * pkg["delta_vec"]
            ).detach().clone()

        vec_to_params(server_model, x_next)

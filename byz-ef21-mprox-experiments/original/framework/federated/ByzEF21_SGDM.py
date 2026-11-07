"""
Byz-EF21-SGDM (Byzantine EF21 with SGD Momentum / Polyak Heavy Ball)

算法流程:
  1. 初始化: x^0, v_i^0 = g_i^0 = ∇f_ξi(x^0)
  2. for t = 0, ..., T-1:
     - 服务器: g^t = F({g_1^t, ..., g_n^t}), x^{t+1} = x^t - γ * g^t
     - 广播 x^{t+1} 给所有 worker
     - 每个诚实 worker i:
         计算 ∇f_ξi(x^{t+1})
         Polyak 动量: v_i^{t+1} = β * v_i^t + (1-β) * ∇f_ξi(x^{t+1})
         压缩: c_i^{t+1} = C(v_i^{t+1} - g_i^t)   (TopK)
         本地更新: g_i^{t+1} = g_i^t + c_i^{t+1}
         发送 c_i^{t+1} 给服务器
     - 服务器: g_i^{t+1} = g_i^t + c_i^{t+1}

特点: 使用 Polyak heavy ball 动量（指数滑动平均），
      与 Byz-EF21-MPROX 的 STORM 动量不同（STORM 使用当前和上一步梯度差来做方差缩减）。
      Byz-EF21-SGDM 只需要一次梯度计算（在 x^{t+1} 处），
      而 Byz-EF21-MPROX 需要两次（x^t 和 x^{t+1}）。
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
def compress(v: torch.Tensor, method: str = "topk", ratio: float = 0.1,
             k: int = None) -> torch.Tensor:
    """
    C(v) — TopK 压缩器 (EF21 系列标配)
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
        d = v.numel()
        kk = k if k is not None else max(1, int(d * ratio))
        kk = min(kk, d)
        idx = torch.randperm(d, device=v.device)[:kk]
        out = torch.zeros_like(v)
        out[idx] = v[idx] * (d / kk)
        return out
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


class ByzEF21_SGDM(FederatedLearning):
    """
    Byzantine EF21 with Polyak Momentum (SGD Momentum).

    与 Byz-EF21-MPROX 的关键区别:
    - 动量: Polyak heavy ball (v = β*v + (1-β)*grad)
      vs MPROX 的 STORM (v = grad_new + (1-β)*(v - grad_old))
    - 每轮只需一次梯度计算 vs MPROX 需要两次
    - 无 proximal 操作

    客户端和服务器各自维护独立的 g_i 副本，
    拜占庭攻击只影响服务器侧。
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
                "beta": 0.01,                # Polyak 动量系数 β
                "compress_method": "topk",   # 压缩器 (EF21 用 TopK)
                "compress_ratio": 0.1,
                "robust_agg": "krum",
                "assumed_byz": 2,
                "krum_multi": 4,
                "byzantine_attack": False,
                "attack_num": 2,
                "attack_type": "sign_flip",
            }

        super(ByzEF21_SGDM, self).__init__(
            name="ByzEF21_SGDM",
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
        super(ByzEF21_SGDM, self).global_init()

        server_model = self.server_config["model"]
        server_model.to(self.device)
        d = sum(p.numel() for p in server_model.parameters())
        self.server_config["d"] = d

        # 客户端: g_vec (本地), v_vec (动量)
        # 服务器: server_g_vec (服务器侧 g_i 副本)
        for i in range(self.client_num):
            self.client_config_list[i]["g_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["v_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["server_g_vec"] = torch.zeros(d, device=self.device)

        # dataloader iter per client
        bs = int(self.config["batch_size"])
        for i in range(self.client_num):
            ds = self.client_config_list[i]["dataset"]
            loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
            self.client_config_list[i]["loader"] = loader
            self.client_config_list[i]["loader_iter"] = iter(loader)

        # 初始化: v_i^0 = g_i^0 = ∇f_ξi(x^0)
        x0 = params_to_vec(server_model).detach().clone()
        for i in range(self.client_num):
            client_model = self.client_config_list[i]["model"]
            client_model.to(self.device)
            vec_to_params(client_model, x0)

            batch = self._next_batch(i)
            gi0, _ = self._stoch_grad(client_model, batch)
            self.client_config_list[i]["g_vec"] = gi0.detach().clone()
            self.client_config_list[i]["v_vec"] = gi0.detach().clone()
            self.client_config_list[i]["server_g_vec"] = gi0.detach().clone()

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

            # 服务器聚合 g_i^t 并更新模型
            self.server_dispatch(t)

            # 每个 worker 计算动量和压缩
            for i in range(self.client_num):
                self.client_update(i, t)

            # 上传 c_i
            for i in range(self.client_num):
                self.client_upload(i, t)

            # 服务器更新 server_g_i
            self.server_aggregate(t)

            loss, score = self.test()
            self.record_data["epoch_test_loss"][t] = loss
            self.record_data["epoch_test_score"][t] = score
            print(f"round {t}, test loss: {loss}, test score: {score}", flush=True)
            print(f"round {t}, train complete\n", flush=True)

    def server_dispatch(self, t: int):
        server_model = self.server_config["model"]
        x_t = params_to_vec(server_model).detach().clone()

        # g^t = F({server_g_1^t, ..., server_g_n^t})
        g_list = [self.client_config_list[i]["server_g_vec"].detach().clone()
                  for i in range(self.client_num)]
        g_agg = self._aggregate_F(g_list)

        gamma = float(self.config["gamma"])
        prox_lam = float(self.config.get("prox_lam", 0.0))
        if prox_lam > 0:
            x_next = x_t - gamma * (g_agg + prox_lam * torch.sign(x_t))
        else:
            x_next = x_t - gamma * g_agg

        self.server_config["x_t"] = x_t
        self.server_config["x_next"] = x_next

        # 广播 x^{t+1}
        for i in range(self.client_num):
            self.client_config_list[i]["queue"].put({
                "type": "active",
                "x_next": x_next,
            })

    def client_update(self, i: int, t: int):
        msg = self.client_config_list[i]["queue"].get()
        assert msg["type"] == "active"
        x_next = msg["x_next"]

        client_model = self.client_config_list[i]["model"]
        client_model.to(self.device)
        vec_to_params(client_model, x_next)

        # 只在 x^{t+1} 处计算一次梯度
        batch = self._next_batch(i)
        grad_next, loss_val = self._stoch_grad(client_model, batch)

        beta = float(self.config["beta"])
        v_old = self.client_config_list[i]["v_vec"]
        g_old = self.client_config_list[i]["g_vec"]

        # Polyak 动量: v_i^{t+1} = β * v_i^t + (1-β) * ∇f(x^{t+1})
        v_new = beta * v_old + (1.0 - beta) * grad_next

        # 压缩: c_i^{t+1} = C(v_i^{t+1} - g_i^t)
        delta = v_new - g_old
        c_i = compress(delta,
                       method=self.config["compress_method"],
                       ratio=float(self.config.get("compress_ratio", 0.1)))

        self.client_config_list[i]["v_vec"] = v_new.detach().clone()
        self.client_config_list[i]["c_vec"] = c_i.detach().clone()

        # 客户端本地更新: g_i^{t+1} = g_i^t + c_i^{t+1}
        self.client_config_list[i]["g_vec"] = (g_old + c_i).detach().clone()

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

        # 更新模型到 x^{t+1}
        x_next = self.server_config["x_next"]
        vec_to_params(server_model, x_next)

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

        # 服务器更新: server_g_i^{t+1} = server_g_i^t + c_i^{t+1}
        for pkg in recv:
            idx = pkg["index"]
            c_i = pkg["c_vec"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + c_i
            ).detach().clone()

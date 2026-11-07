"""
Byz-VR-MARINA (Byzantine-Resilient VR-MARINA)

算法流程:
  1. 初始化: x^0, 每个 worker 计算全梯度 g_i^0 = ∇f_i(x^0)
  2. for t = 0, ..., T-1:
     - 服务器: g^t = F({g_1^t, ..., g_n^t}), x^{t+1} = x^t - γ * g^t
     - 广播 x^t 和 x^{t+1} 给所有 worker
     - 每个诚实 worker i:
         以概率 p:
             g_i^{t+1} = ∇f_i(x^{t+1})     (全梯度，全通信)
         以概率 1-p:
             g_i^{t+1} = g_i^t + C(∇f_ξi(x^{t+1}) - ∇f_ξi(x^t))   (方差缩减 + 压缩)
         发送 g_i^{t+1} 给服务器

特点: VR-MARINA 结合方差缩减和压缩，以概率 p 做全梯度通信来校正。
      在拜占庭场景下对每轮上传的梯度估计做鲁棒聚合。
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


def _full_grad(model, dataset, device, batch_size=64):
    """计算模型在整个数据集上的全梯度"""
    model.train()
    model.zero_grad(set_to_none=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    n_samples = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = nn.CrossEntropyLoss(reduction='sum')(out, y)
        loss.backward()
        total_loss += loss.item()
        n_samples += y.size(0)

    # 平均梯度
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data /= n_samples

    grad_vec = grads_to_vec(model)
    return grad_vec, total_loss / n_samples


class ByzVR_MARINA(FederatedLearning):
    """
    Byzantine-Resilient VR-MARINA.

    每轮以概率 p 做全梯度通信（方差校正），
    以概率 1-p 做压缩的随机梯度差更新。
    服务器对所有 worker 的梯度估计做鲁棒聚合。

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
                "prob_full": 0.1,            # 全梯度概率 p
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

        super(ByzVR_MARINA, self).__init__(
            name="ByzVR_MARINA",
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
        super(ByzVR_MARINA, self).global_init()

        server_model = self.server_config["model"]
        server_model.to(self.device)
        d = sum(p.numel() for p in server_model.parameters())
        self.server_config["d"] = d

        # 客户端本地 g_i 和 服务器侧 g_i (分离)
        for i in range(self.client_num):
            self.client_config_list[i]["g_vec"] = torch.zeros(d, device=self.device)
            self.client_config_list[i]["server_g_vec"] = torch.zeros(d, device=self.device)

        # dataloader iter per client
        bs = int(self.config["batch_size"])
        for i in range(self.client_num):
            ds = self.client_config_list[i]["dataset"]
            loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
            self.client_config_list[i]["loader"] = loader
            self.client_config_list[i]["loader_iter"] = iter(loader)

        # 初始化: g_i^0 = 全梯度 ∇f_i(x^0)
        x0 = params_to_vec(server_model).detach().clone()
        for i in range(self.client_num):
            client_model = self.client_config_list[i]["model"]
            client_model.to(self.device)
            vec_to_params(client_model, x0)

            ds = self.client_config_list[i]["dataset"]
            gi0, _ = _full_grad(client_model, ds, self.device)
            self.client_config_list[i]["g_vec"] = gi0.detach().clone()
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

            # 服务器聚合并更新模型，广播 x^t 和 x^{t+1}
            self.server_dispatch(t)

            # 每个 worker 更新 g_i
            for i in range(self.client_num):
                self.client_update(i, t)

            # 上传新的 g_i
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

        for i in range(self.client_num):
            self.client_config_list[i]["queue"].put({
                "type": "active",
                "x_t": x_t,
                "x_next": x_next,
            })

    def client_update(self, i: int, t: int):
        msg = self.client_config_list[i]["queue"].get()
        assert msg["type"] == "active"
        x_t = msg["x_t"]
        x_next = msg["x_next"]

        client_model = self.client_config_list[i]["model"]
        client_model.to(self.device)

        g_old = self.client_config_list[i]["g_vec"]
        prob_full = float(self.config.get("prob_full", 0.1))

        if torch.rand(1).item() < prob_full:
            # 以概率 p: g_i^{t+1} = ∇f_i(x^{t+1}) (全梯度)
            vec_to_params(client_model, x_next)
            ds = self.client_config_list[i]["dataset"]
            g_new, loss_val = _full_grad(client_model, ds, self.device)
        else:
            # 以概率 1-p: g_i^{t+1} = g_i^t + C(∇f_ξi(x^{t+1}) - ∇f_ξi(x^t))
            batch = self._next_batch(i)

            vec_to_params(client_model, x_t)
            grad_t, _ = self._stoch_grad(client_model, batch)

            vec_to_params(client_model, x_next)
            grad_next, loss_val = self._stoch_grad(client_model, batch)

            diff = grad_next - grad_t
            c_diff = compress(
                diff,
                method=self.config["compress_method"],
                ratio=float(self.config.get("compress_ratio", 0.1)),
                k=self.config.get("compress_k", None),
            )

            g_new = g_old + c_diff

        self.client_config_list[i]["g_vec"] = g_new.detach().clone()
        self.client_config_list[i]["g_new_vec"] = g_new.detach().clone()

        self.record_data['epoch_train_loss'][t] += loss_val / self.client_num

    def client_upload(self, i: int, t: int):
        server_queue = self.server_config["queue"]
        server_queue.put({
            "index": i,
            "g_new_vec": self.client_config_list[i]["g_new_vec"],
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
                    recv[k]["g_new_vec"] = -recv[k]["g_new_vec"]
                elif atype == "same_value":
                    recv[k]["g_new_vec"] = torch.zeros_like(recv[k]["g_new_vec"])
                elif atype == "gaussian":
                    recv[k]["g_new_vec"] = torch.randn_like(recv[k]["g_new_vec"])

        # 服务器更新 server_g_i^{t+1} = 收到的 g_i^{t+1}
        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_g_vec"] = pkg["g_new_vec"].detach().clone()

"""
SingleMomentumStoSign.py
------------------------
Algorithm: SingleMomentum-StoSign (单层 STORM 动量 + 随机符号压缩)

与 DoubleMomentumStoSign 的区别:
  - 保留第一层 STORM 动量估计 v_i
  - **去掉**第二层 EMA 动量估计 u_i
  - 直接对 v_i 做符号压缩: q_i = C_1(v_i)

算法伪代码:
  初始化: v_i^0 = ∇f(x^0), q_i^0 = C_1(v_i^0)
  主循环 t = 0, ..., T-1:
    服务器:
      q̄^t = (1/n) Σ q_i^t
      x^{t+1} = x^t - γ sign(q̄^t)
    客户端 (每个 i ∈ [n]):
      v_i^{t+1} = ∇f_{ξ}(x^{t+1}) + (1-β)[v_i^t - ∇f_{ξ}(x^t)]   # STORM
      q_i^{t+1} = C_1(v_i^{t+1})                                      # 直接压缩 v
  输出: x̂_T

接口与 DoubleMomentumStoSign 完全一致, 可直接嵌入 train_comparison.py 使用。
"""

import copy
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# =====================================================================
#  辅助函数
# =====================================================================

def _params_to_vec(model: nn.Module) -> torch.Tensor:
    """将模型参数展平为一维向量"""
    return torch.cat([p.data.view(-1) for p in model.parameters()], dim=0)


def _vec_to_params(model: nn.Module, vec: torch.Tensor):
    """将一维向量写回模型参数"""
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset + n].view_as(p.data))
        offset += n


def _grad_to_vec(model: nn.Module) -> torch.Tensor:
    """将模型梯度展平为一维向量"""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.data.view(-1))
        else:
            grads.append(torch.zeros(p.numel(), device=p.device))
    return torch.cat(grads, dim=0)


@torch.no_grad()
def _sign_compress(u: torch.Tensor) -> torch.Tensor:
    """
    符号压缩器 C_1(u) = sign(u) ∈ {-1, +1}^d
    规则: u_j >= 0 → +1,  u_j < 0 → -1
    """
    s = torch.ones_like(u)
    s[u < 0] = -1.0
    return s


# =====================================================================
#  SingleMomentum-StoSign 主类
# =====================================================================

class SingleMomentumStoSign:
    """
    SingleMomentum-StoSign 联邦学习算法
    (只保留 STORM 第一层动量, 去掉 EMA 第二层动量)

    参数 (通过 config dict 传入):
        gamma       : float  — 学习率 (步长) γ > 0
        beta        : float  — 动量系数 β ∈ (0, 1)
        batch_size  : int    — 每个客户端的 mini-batch 大小 b

    拜占庭相关 (通过 config dict 传入):
        byzantine_attack : bool  — 是否启用攻击
        attack_num       : int   — 拜占庭节点数 (前 attack_num 个客户端)
        attack_type      : str   — 攻击类型 ("sign_flip", "ipm", "label_flip", "alie")
    """

    def __init__(self, epoch_num, client_num, client_dataset_list,
                 test_dataset, model, model_save_path, device, config):
        self.epoch_num = epoch_num
        self.client_num = client_num
        self.client_dataset_list = client_dataset_list
        self.test_dataset = test_dataset
        self.model = model
        self.device = device
        self.config = config

        # ---------- 超参数 ----------
        self.gamma = float(config.get("gamma", 0.01))
        self.beta = float(config.get("beta", 0.1))
        self.batch_size = int(config.get("batch_size", 32))

        # ---------- 拜占庭参数 ----------
        self.do_attack = bool(config.get("byzantine_attack", False))
        self.attack_num = int(config.get("attack_num", 0)) if self.do_attack else 0
        self.attack_type = config.get("attack_type", "sign_flip")

        # ---------- 记录 ----------
        self.record_data = {
            "epoch_train_loss": [],
            "epoch_test_loss": [],
            "epoch_test_score": [],
        }

    # -----------------------------------------------------------------
    #  主训练循环 — SingleMomentum-StoSign
    # -----------------------------------------------------------------
    def start(self):
        model = self.model.to(self.device)
        n = self.client_num
        f = self.attack_num
        loss_fn = nn.CrossEntropyLoss()

        # ---- 创建每个客户端的 DataLoader ----
        client_loaders = []
        for i in range(n):
            loader = DataLoader(self.client_dataset_list[i],
                                batch_size=self.batch_size,
                                shuffle=True, drop_last=False)
            client_loaders.append(loader)
        client_iters = [iter(loader) for loader in client_loaders]

        # ---- 创建测试 DataLoader ----
        test_loader = DataLoader(self.test_dataset,
                                 batch_size=256, shuffle=False)

        # ================================================================
        #  初始化阶段
        # ================================================================
        d = sum(p.numel() for p in model.parameters())
        x_global = _params_to_vec(model).detach().clone()

        v = [None] * n       # STORM 动量估计 v_i
        q = [None] * n       # 符号压缩向量 q_i
        # 注意: 不再需要 u (第二层 EMA 动量)

        # --- 初始化每个客户端的 v_i^0, q_i^0 ---
        for i in range(n):
            batch_x, batch_y = self._get_batch(client_iters[i], client_loaders[i], i)
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

            _vec_to_params(model, x_global)
            model.zero_grad()
            out = model(batch_x)
            loss = loss_fn(out, batch_y)
            loss.backward()
            grad_vec = _grad_to_vec(model)

            v[i] = grad_vec.detach().clone()       # v_i^0 = ∇f(x^0)
            q[i] = _sign_compress(v[i])            # q_i^0 = C_1(v_i^0)  (直接压缩 v)

        # --- 对拜占庭节点施加攻击 (初始轮 q) ---
        if self.do_attack and f > 0:
            self._apply_attack_on_q(q, f)

        # ================================================================
        #  主循环
        # ================================================================
        for t in range(self.epoch_num):
            gamma_t = self.gamma

            # ==========================================================
            #  服务器端
            # ==========================================================
            # q̄^t = (1/n) Σ q_i^t
            Q = torch.stack(q, dim=0)
            q_bar = Q.mean(dim=0)

            # x^{t+1} = x^t - γ sign(q̄^t)
            r = _sign_compress(q_bar)
            x_old = x_global.clone()
            x_global = x_global - gamma_t * r

            # ==========================================================
            #  客户端
            # ==========================================================
            for i in range(n):
                batch_x, batch_y = self._get_batch(client_iters[i], client_loaders[i], i)
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                # 计算 ∇f_{ξ}(x^{t+1})
                _vec_to_params(model, x_global)
                model.zero_grad()
                out_new = model(batch_x)
                loss_new = loss_fn(out_new, batch_y)
                loss_new.backward()
                g_new = _grad_to_vec(model).detach().clone()

                # 计算 ∇f_{ξ}(x^t) (同一个 batch, 旧模型)
                _vec_to_params(model, x_old)
                model.zero_grad()
                out_old = model(batch_x)
                loss_old = loss_fn(out_old, batch_y)
                loss_old.backward()
                g_old = _grad_to_vec(model).detach().clone()

                # STORM 动量: v_i^{t+1} = ∇f_{ξ}(x^{t+1}) + (1-β)[v_i^t - ∇f_{ξ}(x^t)]
                v[i] = g_new + (1.0 - self.beta) * (v[i] - g_old)

                # 直接对 v 做符号压缩 (无第二层 EMA)
                # q_i^{t+1} = C_1(v_i^{t+1})
                q[i] = _sign_compress(v[i])

            # --- 对拜占庭节点施加攻击 ---
            if self.do_attack and f > 0:
                self._apply_attack_on_q(q, f)

            # ==========================================================
            #  将全局模型写回 & 评估
            # ==========================================================
            _vec_to_params(model, x_global)

            train_loss = self._eval_train_loss(model, client_loaders, loss_fn)
            test_loss, test_acc = self._evaluate(model, test_loader, loss_fn)

            self.record_data["epoch_train_loss"].append(train_loss)
            self.record_data["epoch_test_loss"].append(test_loss)
            self.record_data["epoch_test_score"].append(test_acc)

            if (t + 1) % 50 == 0 or t == 0 or t == self.epoch_num - 1:
                print(f"    [SglMom-StoSign] epoch {t+1}/{self.epoch_num} "
                      f"train_loss={train_loss:.4f} test_loss={test_loss:.4f} "
                      f"test_acc={test_acc:.4f} γ_t={gamma_t:.5f}")

    # -----------------------------------------------------------------
    #  拜占庭攻击 (应用在符号向量 q 上)
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _apply_attack_on_q(self, q_list, f):
        """对前 f 个客户端的 q 向量施加拜占庭攻击。"""
        n = len(q_list)
        f = min(f, n)
        if f <= 0:
            return

        honest_qs = [q_list[k] for k in range(f, n)]

        if self.attack_type == "sign_flip":
            for k in range(f):
                q_list[k] = -q_list[k]

        elif self.attack_type == "ipm":
            if len(honest_qs) > 0:
                honest_mean = torch.stack(honest_qs).mean(dim=0)
                eps = 0.1
                for k in range(f):
                    q_list[k] = -eps * honest_mean
            else:
                for k in range(f):
                    q_list[k] = torch.zeros_like(q_list[k])

        elif self.attack_type == "label_flip":
            if len(honest_qs) > 0:
                honest_mean = torch.stack(honest_qs).mean(dim=0)
                for k in range(f):
                    q_list[k] = -honest_mean
            else:
                for k in range(f):
                    q_list[k] = torch.zeros_like(q_list[k])

        elif self.attack_type == "alie":
            if len(honest_qs) > 1:
                stacked = torch.stack(honest_qs)
                mu = stacked.mean(dim=0)
                sigma = stacked.std(dim=0)
                ratio = (n - f - 1) / max(1, n - f)
                ratio = min(max(ratio, 0.5), 0.999)
                z = self._approx_inv_norm(ratio)
                for k in range(f):
                    q_list[k] = mu + z * sigma
            else:
                for k in range(f):
                    q_list[k] = -q_list[k]

        else:
            for k in range(f):
                q_list[k] = -q_list[k]

    @staticmethod
    def _approx_inv_norm(p):
        """标准正态分布 Φ^{-1}(p) 的近似 (Abramowitz & Stegun)"""
        if p <= 0.0:
            return -3.0
        if p >= 1.0:
            return 3.0
        if p < 0.5:
            return -SingleMomentumStoSign._approx_inv_norm(1.0 - p)
        t = math.sqrt(-2.0 * math.log(1.0 - p))
        c0, c1, c2 = 2.515517, 0.802853, 0.010328
        d1, d2, d3 = 1.432788, 0.189269, 0.001308
        return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)

    # -----------------------------------------------------------------
    #  辅助: 获取 batch
    # -----------------------------------------------------------------
    def _get_batch(self, iterator, loader, idx):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            return batch[0], batch[1]
        raise ValueError(f"Client {idx}: unexpected batch format")

    # -----------------------------------------------------------------
    #  辅助: 训练损失评估
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _eval_train_loss(self, model, client_loaders, loss_fn):
        model.eval()
        total_loss = 0.0
        count = 0
        for loader in client_loaders:
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                out = model(batch_x)
                total_loss += loss_fn(out, batch_y).item() * batch_x.size(0)
                count += batch_x.size(0)
                break
        model.train()
        return total_loss / max(count, 1)

    # -----------------------------------------------------------------
    #  辅助: 测试评估
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _evaluate(self, model, test_loader, loss_fn):
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            out = model(batch_x)
            total_loss += loss_fn(out, batch_y).item() * batch_x.size(0)
            pred = out.argmax(dim=1)
            correct += (pred == batch_y).sum().item()
            total += batch_x.size(0)
        model.train()
        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

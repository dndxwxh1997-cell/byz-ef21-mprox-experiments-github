"""Original train_comparison.py numerical definitions and configurations.

Definitions from lines 59–419 and 473–549 are reproduced verbatim. The CLI
and unrelated dataset/model factories live outside this source extract.
"""

import math
import torch
import torch.nn as nn

from framework.federated.ByzEF21MProx import ByzEF21MProx
from framework.federated.BR_CSGD import BR_CSGD
from framework.federated.BR_DIANA import BR_DIANA
from framework.federated.ByzVR_MARINA import ByzVR_MARINA
from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM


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
    """
    RFA — 几何中位数 (Weiszfeld 迭代)
    """
    G = torch.stack(vec_list, dim=0)  # (m, d)
    y = G.mean(dim=0)                 # 初始点: 均值
    for _ in range(max_iter):
        dists = torch.norm(G - y.unsqueeze(0), dim=1, keepdim=True)  # (m,1)
        dists = torch.clamp(dists, min=1e-10)
        weights = 1.0 / dists                          # (m,1)
        y_new = (weights * G).sum(dim=0) / weights.sum()
        if torch.norm(y_new - y) < tol:
            break
        y = y_new
    return y


@torch.no_grad()
def coordinate_wise_median_torch(vec_list):
    """CWMed — 逐坐标中位数"""
    G = torch.stack(vec_list, dim=0)  # (m, d)
    return G.median(dim=0).values


@torch.no_grad()
def coordinate_wise_trimmed_mean_torch(vec_list, trim_num=None):
    """
    CWTM — 逐坐标裁剪均值
    每个坐标去掉最大和最小各 trim_num 个值后取均值。
    """
    G = torch.stack(vec_list, dim=0)   # (m, d)
    m = G.shape[0]
    if trim_num is None:
        trim_num = max(1, m // 5)      # 默认裁掉 20%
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
    """
    对 recv 列表中前 attack_num 个消息施加拜占庭攻击。

    参数:
        recv: list of dict, 每个 dict 包含 msg_key 对应的向量
        msg_key: str, 消息中的向量 key (如 "c_vec", "delta_vec", "g_new_vec")
        attack_type: str, 攻击类型 ("sign_flip", "ipm", "label_flip", "alie")
        attack_num: int, 拜占庭节点数
    """
    if attack_num <= 0 or len(recv) == 0:
        return

    n = len(recv)
    f = min(attack_num, n)

    # 收集诚实 worker 的向量 (用于 IPM/LF/ALIE)
    honest_vecs = [recv[k][msg_key] for k in range(f, n)]

    if attack_type == "sign_flip":
        # SF: 直接取反
        for k in range(f):
            recv[k][msg_key] = -recv[k][msg_key]

    elif attack_type == "ipm":
        # IPM: -ε × 诚实均值
        if len(honest_vecs) > 0:
            honest_mean = torch.stack(honest_vecs).mean(dim=0)
            eps = 0.1
            for k in range(f):
                recv[k][msg_key] = -eps * honest_mean
        else:
            for k in range(f):
                recv[k][msg_key] = torch.zeros_like(recv[k][msg_key])

    elif attack_type == "label_flip":
        # LF: 模拟标签翻转 → 发送诚实均值的负方向
        if len(honest_vecs) > 0:
            honest_mean = torch.stack(honest_vecs).mean(dim=0)
            for k in range(f):
                recv[k][msg_key] = -honest_mean
        else:
            for k in range(f):
                recv[k][msg_key] = torch.zeros_like(recv[k][msg_key])

    elif attack_type == "alie":
        # ALIE: mean + z × std (just barely enough to shift the aggregation)
        if len(honest_vecs) > 1:
            stacked = torch.stack(honest_vecs)
            mu = stacked.mean(dim=0)
            sigma = stacked.std(dim=0)
            # z_max ≈ Φ^{-1}((n-f-1)/(n-f))
            ratio = (n - f - 1) / max(1, n - f)
            ratio = min(max(ratio, 0.5), 0.999)
            # 近似 Φ^{-1}(p) — Beasley-Springer-Moro 近似
            z = _approx_inv_norm(ratio)
            for k in range(f):
                recv[k][msg_key] = mu + z * sigma
        else:
            for k in range(f):
                recv[k][msg_key] = -recv[k][msg_key]

    else:
        # fallback: sign_flip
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
    # rational approx for 0.5 < p < 1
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
#  Section 5: 五个算法的扩展子类
# =====================================================================

# ---------- 1. BR-CSGD ----------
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


# ---------- 2. BR-DIANA ----------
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


# ---------- 3. Byz-VR-MARINA ----------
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


# ---------- 4. Byz-EF21-SGDM ----------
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


# ---------- 5. Byz-EF21-MPROX (你的算法) ----------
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


# 方法名 → 扩展子类
METHOD_CLASS_MAP = {
    "BR-CSGD":         BR_CSGD_Ext,
    "BR-DIANA":         BR_DIANA_Ext,
    "Byz-VR-MARINA":    ByzVR_MARINA_Ext,
    "Byz-EF21-SGDM":    ByzEF21_SGDM_Ext,
    "Byz-EF21-MPROX":   ByzEF21MProx_Ext,
}

METHODS = list(METHOD_CLASS_MAP.keys())

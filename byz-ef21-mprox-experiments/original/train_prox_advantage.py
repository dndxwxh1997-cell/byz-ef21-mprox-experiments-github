"""
train_prox_advantage.py
-----------------------
专门验证 Byz-EF21-MPROX 的 proximal 正则化优势。

实验设计（三组对比）：

Exp-A  稀疏化能力
    比较 MPROX(L1) vs SGDM(无prox) vs MPROX(无prox)
    指标: test_acc + 模型参数稀疏率 (|w|<ε 的比例)

Exp-B  泛化能力（Non-IID 数据分布）
    在 Non-IID Dirichlet(α=0.1) 下
    MPROX(L1/L2) vs SGDM  拜占庭攻击下的 test_acc
    正则化在数据异构场景下更能防止过拟合

Exp-C  正则化强度消融
    固定聚合器和攻击，扫描 prox_lam ∈ {0, 1e-4, 1e-3, 1e-2}
    展示正则化强度对 acc 和 sparsity 的影响曲线

用法:
    python train_prox_advantage.py --exp A        # 稀疏化对比
    python train_prox_advantage.py --exp B        # Non-IID 泛化
    python train_prox_advantage.py --exp C        # 消融
    python train_prox_advantage.py --exp all      # 全跑
    python train_prox_advantage.py --plot_only    # 只画图
"""

import argparse
import copy
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ---- 算法 ----
from framework.federated.ByzEF21MProx import ByzEF21MProx
from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM

# ---- 数据 & 模型 ----
from model import CNN, Linear, MLP
from datasets import MnistDataset, FashionMnistDataset
from utils.dataset import split_iid, split_noniid_dirichlet

# ---- 导入 train_comparison 里已定义的工具 ----
from train_comparison import (
    params_to_vec, vec_to_params,
    geometric_median_torch, coordinate_wise_median_torch,
    coordinate_wise_trimmed_mean_torch,
    multi_krum_vectors,
    apply_byzantine_attack,
    ExtendedRobustMixin,
    NumpyEncoder, convert_record,
)


# =====================================================================
#  扩展子类（支持全部聚合器和攻击）
# =====================================================================
class ByzEF21MProx_Ext(ExtendedRobustMixin, ByzEF21MProx):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        vec_to_params(server_model, self.server_config["x_next"])

        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "c_vec")

        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + pkg["c_vec"]
            ).detach().clone()


class ByzEF21_SGDM_Ext(ExtendedRobustMixin, ByzEF21_SGDM):
    def server_aggregate(self, t: int):
        server_queue = self.server_config["queue"]
        server_model = self.server_config["model"]
        server_model.to(self.device)
        vec_to_params(server_model, self.server_config["x_next"])

        recv = []
        for _ in range(self.client_num):
            recv.append(server_queue.get())
        self._apply_attack(recv, "c_vec")

        for pkg in recv:
            idx = pkg["index"]
            self.client_config_list[idx]["server_g_vec"] = (
                self.client_config_list[idx]["server_g_vec"] + pkg["c_vec"]
            ).detach().clone()


# =====================================================================
#  稀疏率计算
# =====================================================================
def compute_sparsity(model: nn.Module, threshold: float = 1e-3) -> float:
    """计算模型参数中绝对值小于 threshold 的比例"""
    total = 0
    sparse = 0
    for p in model.parameters():
        total += p.numel()
        sparse += (p.data.abs() < threshold).sum().item()
    return sparse / total if total > 0 else 0.0


# =====================================================================
#  支持稀疏率记录的 MPROX 子类
# =====================================================================
class ByzEF21MProx_Sparsity(ByzEF21MProx_Ext):
    """在每轮 test 后额外记录稀疏率"""

    def train(self):
        T = self.epoch_num
        self.server_config.setdefault("sparsity_record", [0.0] * T)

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

            # 记录稀疏率
            spar = compute_sparsity(self.server_config["model"])
            self.server_config["sparsity_record"][t] = spar

            print(f"round {t}, test loss: {loss:.4f}, "
                  f"acc: {score:.4f}, sparsity: {spar:.4f}", flush=True)

        # Line 12: 随机输出
        x_history = self.server_config["x_history"]
        rand_idx = np.random.randint(0, len(x_history))
        vec_to_params(self.server_config["model"], x_history[rand_idx])


class ByzEF21_SGDM_Sparsity(ByzEF21_SGDM_Ext):
    """SGDM 也记录稀疏率，用于公平对比"""

    def train(self):
        T = self.epoch_num
        self.server_config.setdefault("sparsity_record", [0.0] * T)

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

            spar = compute_sparsity(self.server_config["model"])
            self.server_config["sparsity_record"][t] = spar

            print(f"round {t}, test loss: {loss:.4f}, "
                  f"acc: {score:.4f}, sparsity: {spar:.4f}", flush=True)


# =====================================================================
#  通用 run_single
# =====================================================================
def run_single(cls, config, epoch_num, client_num,
               client_dataset_list, test_dataset, base_model, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_copy = copy.deepcopy(base_model)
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
    return fl


def extract_record(fl):
    record = convert_record(fl.record_data)
    sparsity = fl.server_config.get("sparsity_record", [])
    return {
        "test_acc":  record.get("epoch_test_score", []),
        "test_loss": record.get("epoch_test_loss", []),
        "train_loss": record.get("epoch_train_loss", []),
        "sparsity":  [float(s) for s in sparsity],
    }


# =====================================================================
#  基础配置生成
# =====================================================================
def base_mprox_config(prox_type="none", prox_lam=0.0,
                      agg="rfa", atk="sign_flip", attack_num=2):
    return {
        "batch_size": 10,
        "gamma": 0.01,
        "beta": 0.1,
        "compress_method": "topk",
        "compress_ratio": 0.1,
        "prox_type": prox_type,
        "prox_lam": prox_lam,
        "robust_agg": agg,
        "assumed_byz": attack_num,
        "krum_multi": 4,
        "byzantine_attack": True,
        "attack_num": attack_num,
        "attack_type": atk,
    }


def base_sgdm_config(agg="rfa", atk="sign_flip", attack_num=2):
    return {
        "batch_size": 10,
        "gamma": 0.01,
        "beta": 0.1,
        "compress_method": "topk",
        "compress_ratio": 0.1,
        "robust_agg": agg,
        "assumed_byz": attack_num,
        "krum_multi": 4,
        "byzantine_attack": True,
        "attack_num": attack_num,
        "attack_type": atk,
    }


# =====================================================================
#  Exp-A: 稀疏化能力对比
# =====================================================================
def run_exp_a(args, out_dir):
    """
    三条曲线对比:
      MPROX(L1,lam=1e-3)  — 有 L1 正则化
      MPROX(no prox)      — 无正则化基线
      SGDM                — 无法做 proximal (对照)
    两个子图: Test Accuracy + Model Sparsity
    每种设定 seeds 个种子取平均
    """
    print("\n" + "="*60)
    print("Exp-A: 稀疏化能力对比")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu else "cpu")

    ds = MnistDataset(ceil=args.data_ceil)
    ts = MnistDataset(train=False, ceil=args.test_ceil)
    client_dataset_list = split_iid(ds, args.clients)
    base_model = CNN(in_channels=1, num_classes=10, model_path=None)

    variants = {
        "MPROX (L1, λ=1e-3)": {
            "cls": ByzEF21MProx_Sparsity,
            "config_fn": lambda: base_mprox_config("l1", 1e-3, "rfa", "sign_flip"),
        },
        "MPROX (no prox)": {
            "cls": ByzEF21MProx_Sparsity,
            "config_fn": lambda: base_mprox_config("none", 0.0, "rfa", "sign_flip"),
        },
        "SGDM (no prox)": {
            "cls": ByzEF21_SGDM_Sparsity,
            "config_fn": lambda: base_sgdm_config("rfa", "sign_flip"),
        },
    }

    seeds = args.seeds
    results = {name: {"test_acc": [], "sparsity": []} for name in variants}

    for seed in seeds:
        for name, info in variants.items():
            print(f"  seed={seed}  {name} ...", end=" ", flush=True)
            t0 = time.time()
            fl = run_single(info["cls"], info["config_fn"](),
                            args.epochs, args.clients,
                            client_dataset_list, ts, base_model, device, seed)
            rec = extract_record(fl)
            results[name]["test_acc"].append(rec["test_acc"])
            results[name]["sparsity"].append(rec["sparsity"])
            print(f"done ({time.time()-t0:.0f}s)  "
                  f"final_acc={rec['test_acc'][-1]:.4f}  "
                  f"final_sparsity={rec['sparsity'][-1]:.4f}")

    # 保存
    save_path = os.path.join(out_dir, "exp_a_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, cls=NumpyEncoder, indent=2)
    print(f"[已保存] {save_path}")

    # 画图
    _plot_exp_a(results, args.epochs, out_dir)
    return results


def _plot_exp_a(results, epochs, out_dir):
    styles = {
        "MPROX (L1, λ=1e-3)": {"color": "#d62728", "ls": "-",  "lw": 2.5},
        "MPROX (no prox)":     {"color": "#9467bd", "ls": "--", "lw": 1.8},
        "SGDM (no prox)":      {"color": "#1f77b4", "ls": "-.", "lw": 1.8},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(1, epochs + 1)

    for name, data in results.items():
        sty = styles[name]

        for metric, ax, ylabel, title in [
            ("test_acc",  axes[0], "Test Accuracy",   "(a) Test Accuracy"),
            ("sparsity",  axes[1], "Model Sparsity\n(|w|<1e-3 ratio)", "(b) Model Sparsity"),
        ]:
            runs = np.array(data[metric])
            if runs.ndim == 1 or runs.shape[0] == 0:
                continue
            mn = runs.mean(axis=0)[:epochs]
            se = runs.std(axis=0)[:epochs] / max(1, np.sqrt(runs.shape[0]))
            ex = np.arange(1, len(mn) + 1)
            ax.plot(ex, mn, color=sty["color"], ls=sty["ls"],
                    lw=sty["lw"], label=name)
            ax.fill_between(ex, mn - se, mn + se, alpha=0.1, color=sty["color"])

    for ax, ylabel, title in [
        (axes[0], "Test Accuracy",  "(a) Test Accuracy"),
        (axes[1], "Sparsity Ratio", "(b) Model Sparsity  (|w| < 1e-3)"),
    ]:
        ax.set_xlabel("Round", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))

    # 在稀疏率图上加注解，突出 SGDM 无法稀疏
    axes[1].annotate("SGDM 无法通过\nproximal 稀疏化",
                     xy=(epochs * 0.7, 0.01),
                     xytext=(epochs * 0.45, 0.05),
                     fontsize=9, color="#1f77b4",
                     arrowprops=dict(arrowstyle="->", color="#1f77b4"))

    fig.suptitle("Exp-A: L1 Proximal Regularization —— Sparsity vs Accuracy\n"
                 "Aggregator=RFA, Attack=Sign Flip, 10 workers (2 Byzantine)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "exp_a_sparsity.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    print(f"[已保存] {path}")
    plt.close()


# =====================================================================
#  Exp-B: Non-IID 泛化对比 (3×2 网格: 3聚合器 × 2数据分布)
# =====================================================================
def run_exp_b(args, out_dir):
    """
    IID vs Non-IID(Dirichlet α=0.1) 两种分布下
    MPROX(L1) / MPROX(no prox) / SGDM 的 test_acc 对比
    展示正则化在异构数据下的泛化优势
    聚合器: RFA / CWMed / CWTM  (3行)
    数据分布: IID / NonIID       (2列)
    """
    print("\n" + "="*60)
    print("Exp-B: Non-IID 泛化对比")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu else "cpu")

    ds = MnistDataset(ceil=args.data_ceil)
    ts = MnistDataset(train=False, ceil=args.test_ceil)
    base_model = CNN(in_channels=1, num_classes=10, model_path=None)

    agg_list = [("RFA", "rfa"), ("CWMed", "cwmed"), ("CWTM", "cwtm")]
    dist_list = [
        ("IID",     lambda: split_iid(ds, args.clients)),
        ("Non-IID\n(Dir α=0.1)", lambda: split_noniid_dirichlet(ds, args.clients, alpha=0.5)),
    ]
    variants = {
        "MPROX (L1, λ=1e-3)": ("mprox_l1",  ByzEF21MProx_Sparsity,
                                 lambda agg: base_mprox_config("l1", 1e-3, agg, "sign_flip")),
        "MPROX (no prox)":     ("mprox_none", ByzEF21MProx_Sparsity,
                                 lambda agg: base_mprox_config("none", 0.0, agg, "sign_flip")),
        "SGDM (no prox)":      ("sgdm",       ByzEF21_SGDM_Sparsity,
                                 lambda agg: base_sgdm_config(agg, "sign_flip")),
    }
    seeds = args.seeds

    # 结果: results[agg_name][dist_name][variant_name] = list of test_acc curves
    results = {}
    for agg_name, _ in agg_list:
        results[agg_name] = {}
        for dist_name, _ in dist_list:
            results[agg_name][dist_name] = {name: [] for name in variants}

    for agg_name, agg_key in agg_list:
        for dist_name, dist_fn in dist_list:
            for seed in seeds:
                client_dataset_list = dist_fn()
                for var_name, (_, cls, cfg_fn) in variants.items():
                    print(f"  {agg_name}|{dist_name.split(chr(10))[0]}|{var_name}|seed={seed}",
                          end=" ... ", flush=True)
                    t0 = time.time()
                    fl = run_single(cls, cfg_fn(agg_key),
                                    args.epochs, args.clients,
                                    client_dataset_list, ts, base_model, device, seed)
                    rec = extract_record(fl)
                    results[agg_name][dist_name][var_name].append(rec["test_acc"])
                    print(f"done ({time.time()-t0:.0f}s) "
                          f"acc={rec['test_acc'][-1]:.4f}")

    save_path = os.path.join(out_dir, "exp_b_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, cls=NumpyEncoder, indent=2)
    print(f"[已保存] {save_path}")

    _plot_exp_b(results, agg_list, dist_list, list(variants.keys()), args.epochs, out_dir)
    return results


def _plot_exp_b(results, agg_list, dist_list, variant_names, epochs, out_dir):
    styles = {
        "MPROX (L1, λ=1e-3)": {"color": "#d62728", "ls": "-",  "lw": 2.5},
        "MPROX (no prox)":     {"color": "#9467bd", "ls": "--", "lw": 1.8},
        "SGDM (no prox)":      {"color": "#1f77b4", "ls": "-.", "lw": 1.8},
    }

    n_rows = len(agg_list)
    n_cols = len(dist_list)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.5 * n_rows),
                             squeeze=False)

    for row, (agg_name, _) in enumerate(agg_list):
        for col, (dist_name, _) in enumerate(dist_list):
            ax = axes[row][col]
            for var_name in variant_names:
                runs = results[agg_name][dist_name][var_name]
                if not runs:
                    continue
                arr = np.array(runs)
                mn = arr.mean(axis=0)[:epochs]
                se = arr.std(axis=0)[:epochs] / max(1, np.sqrt(arr.shape[0]))
                ex = np.arange(1, len(mn) + 1)
                sty = styles[var_name]
                ax.plot(ex, mn, color=sty["color"], ls=sty["ls"],
                        lw=sty["lw"], label=var_name)
                ax.fill_between(ex, mn - se, mn + se, alpha=0.1, color=sty["color"])

            clean_dist = dist_name.replace("\n", " ")
            ax.set_title(f"{agg_name}  |  {clean_dist}", fontsize=10, fontweight="bold")
            if row == n_rows - 1:
                ax.set_xlabel("Round", fontsize=9)
            if col == 0:
                ax.set_ylabel("Test Accuracy", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            if row == 0 and col == n_cols - 1:
                ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Exp-B: IID vs Non-IID — Effect of L1 Proximal Regularization\n"
                 "Attack=Sign Flip, 10 workers (2 Byzantine)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "exp_b_noniid.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    print(f"[已保存] {path}")
    plt.close()


# =====================================================================
#  Exp-C: 正则化强度消融 (λ sweep)
# =====================================================================
def run_exp_c(args, out_dir):
    """
    固定 RFA + Sign Flip，扫描 prox_lam:
      MPROX(L1, λ=0)      → 等同于无正则化
      MPROX(L1, λ=1e-4)
      MPROX(L1, λ=1e-3)   → 推荐配置
      MPROX(L1, λ=1e-2)
      SGDM (参照线)

    双 y 轴子图: 左轴 test_acc, 右轴 sparsity
    """
    print("\n" + "="*60)
    print("Exp-C: 正则化强度消融 (λ sweep)")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu else "cpu")

    ds = MnistDataset(ceil=args.data_ceil)
    ts = MnistDataset(train=False, ceil=args.test_ceil)
    client_dataset_list = split_iid(ds, args.clients)
    base_model = CNN(in_channels=1, num_classes=10, model_path=None)

    lam_list = [0.0, 1e-4, 1e-3, 1e-2]
    seeds = args.seeds

    # results[lam_key] = {"test_acc": [...], "sparsity": [...]}
    results = {}
    for lam in lam_list:
        key = f"MPROX(L1,λ={lam:.0e})" if lam > 0 else "MPROX(λ=0/no prox)"
        results[key] = {"test_acc": [], "sparsity": []}

    results["SGDM (no prox)"] = {"test_acc": [], "sparsity": []}

    for lam in lam_list:
        key = f"MPROX(L1,λ={lam:.0e})" if lam > 0 else "MPROX(λ=0/no prox)"
        for seed in seeds:
            print(f"  {key}|seed={seed}", end=" ... ", flush=True)
            t0 = time.time()
            cfg = base_mprox_config("l1" if lam > 0 else "none", lam, "rfa", "sign_flip")
            fl = run_single(ByzEF21MProx_Sparsity, cfg,
                            args.epochs, args.clients,
                            client_dataset_list, ts, base_model, device, seed)
            rec = extract_record(fl)
            results[key]["test_acc"].append(rec["test_acc"])
            results[key]["sparsity"].append(rec["sparsity"])
            print(f"done ({time.time()-t0:.0f}s) "
                  f"acc={rec['test_acc'][-1]:.4f} "
                  f"sparsity={rec['sparsity'][-1]:.4f}")

    # SGDM 参照
    for seed in seeds:
        print(f"  SGDM|seed={seed}", end=" ... ", flush=True)
        t0 = time.time()
        fl = run_single(ByzEF21_SGDM_Sparsity, base_sgdm_config("rfa", "sign_flip"),
                        args.epochs, args.clients,
                        client_dataset_list, ts, base_model, device, seed)
        rec = extract_record(fl)
        results["SGDM (no prox)"]["test_acc"].append(rec["test_acc"])
        results["SGDM (no prox)"]["sparsity"].append(rec["sparsity"])
        print(f"done ({time.time()-t0:.0f}s) acc={rec['test_acc'][-1]:.4f}")

    save_path = os.path.join(out_dir, "exp_c_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, cls=NumpyEncoder, indent=2)
    print(f"[已保存] {save_path}")

    _plot_exp_c(results, lam_list, args.epochs, out_dir)
    _print_ablation_table(results, args.epochs)
    return results


def _plot_exp_c(results, lam_list, epochs, out_dir):
    # 颜色渐变：λ 越大颜色越深
    cmap = plt.cm.Reds
    lam_colors = {
        "MPROX(λ=0/no prox)":    cmap(0.25),
        "MPROX(L1,λ=1e-04)":     cmap(0.45),
        "MPROX(L1,λ=1e-03)":     cmap(0.65),
        "MPROX(L1,λ=1e-02)":     cmap(0.85),
        "SGDM (no prox)":        "#1f77b4",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, data in results.items():
        color = lam_colors.get(name, "gray")
        ls = "-." if "SGDM" in name else "-"
        lw = 2.0 if "SGDM" in name else 1.8

        for metric, ax in [("test_acc", axes[0]), ("sparsity", axes[1])]:
            runs = np.array(data[metric])
            if runs.ndim == 1 or runs.shape[0] == 0:
                continue
            mn = runs.mean(axis=0)[:epochs]
            se = runs.std(axis=0)[:epochs] / max(1, np.sqrt(runs.shape[0]))
            ex = np.arange(1, len(mn) + 1)
            ax.plot(ex, mn, color=color, ls=ls, lw=lw, label=name)
            ax.fill_between(ex, mn - se, mn + se, alpha=0.08, color=color)

    axes[0].set_title("(a) Test Accuracy vs λ", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Round"); axes[0].set_ylabel("Test Accuracy")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    axes[1].set_title("(b) Model Sparsity vs λ  (|w| < 1e-3)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Round"); axes[1].set_ylabel("Sparsity Ratio")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))

    fig.suptitle("Exp-C: Ablation on Proximal Regularization Strength (λ)\n"
                 "Aggregator=RFA, Attack=Sign Flip, 10 workers (2 Byzantine)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(out_dir, "exp_c_ablation.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    print(f"[已保存] {path}")
    plt.close()


def _print_ablation_table(results, epochs):
    print("\n" + "="*70)
    print(f"{'Method':<25}  {'Final Acc':>10}  {'Final Sparsity':>15}")
    print("-"*70)
    for name, data in results.items():
        accs = np.array(data["test_acc"])
        spars = np.array(data["sparsity"])
        fa = accs.mean(axis=0)[-1] if accs.size > 0 else float('nan')
        fs = spars.mean(axis=0)[-1] if spars.size > 0 else float('nan')
        print(f"{name:<25}  {fa:>10.4f}  {fs:>15.4f}")
    print("="*70)


# =====================================================================
#  只画图（从已有 JSON 重绘）
# =====================================================================
def plot_only(out_dir, epochs):
    for exp, plot_fn in [
        ("exp_a_results.json", lambda d: _plot_exp_a(d, epochs, out_dir)),
        ("exp_c_results.json", lambda d: _plot_exp_c(
            d, [0.0, 1e-4, 1e-3, 1e-2], epochs, out_dir)),
    ]:
        path = os.path.join(out_dir, exp)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            plot_fn(data)
            print(f"重绘: {exp}")
        else:
            print(f"找不到 {path}，跳过")

    # Exp-B 需要额外信息
    b_path = os.path.join(out_dir, "exp_b_results.json")
    if os.path.exists(b_path):
        with open(b_path) as f:
            data = json.load(f)
        agg_list = [("RFA", "rfa"), ("CWMed", "cwmed"), ("CWTM", "cwtm")]
        dist_list = [("IID", None), ("Non-IID\n(Dir α=0.1)", None)]
        variants = ["MPROX (L1, λ=1e-3)", "MPROX (no prox)", "SGDM (no prox)"]
        _plot_exp_b(data, agg_list, dist_list, variants, epochs, out_dir)


# =====================================================================
#  入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Proximal 正则化优势验证实验")
    parser.add_argument("--exp", type=str, default="all",
                        choices=["A", "B", "C", "all"],
                        help="运行哪个实验 (默认: all)")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--data_ceil", type=int, default=10000)
    parser.add_argument("--test_ceil", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44],
                        help="随机种子 (默认: 42,43,44)")
    parser.add_argument("--gpu", action="store_true", default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="runs_prox")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式: 50轮, 少量数据")
    args = parser.parse_args()

    if args.cpu:
        args.gpu = False
    if args.quick:
        args.epochs = 50
        args.data_ceil = 2000
        args.test_ceil = 500
        print(">>> 快速测试模式")

    os.makedirs(args.out, exist_ok=True)

    print("="*60)
    print("  Proximal 正则化优势实验")
    print(f"  轮次={args.epochs}  客户端={args.clients}")
    print(f"  种子={args.seeds}  输出={args.out}")
    print("="*60)

    if args.plot_only:
        plot_only(args.out, args.epochs)
        return

    if args.exp in ("A", "all"):
        run_exp_a(args, args.out)
    if args.exp in ("B", "all"):
        run_exp_b(args, args.out)
    if args.exp in ("C", "all"):
        run_exp_c(args, args.out)

    print(f"\n全部完成！输出目录: {args.out}/")
    print("画图命令: python train_prox_advantage.py --plot_only")


if __name__ == "__main__":
    main()

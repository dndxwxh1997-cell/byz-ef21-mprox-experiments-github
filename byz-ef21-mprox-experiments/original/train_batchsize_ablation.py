
"""
train_batchsize_ablation.py
----------------------------
Byz-EF21-MPROX 在不同 batch size (1, 8, 32, 128) 下的消融实验。

实验维度:
  batch_size: [1, 8, 32, 128]
  聚合器:     RFA, CWMed, CWTM
  攻击:       SF, IPM, LF, ALIE
  种子:       3 个种子取平均 ± std

用法:
    # 默认: MNIST + CNN, 1000 轮, 20 客户端
    python train_batchsize_ablation.py

    # 快速测试
    python train_batchsize_ablation.py --quick

    # 自定义
    python train_batchsize_ablation.py --dataset cifar10 --model resnet --epochs 500

    # 只画图
    python train_batchsize_ablation.py --plot_only

    # 自定义 batch size 列表
    python train_batchsize_ablation.py --batch_sizes 1 4 16 64 256
"""

import argparse
import json
import os
import sys
import copy
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# ---- 算法导入 ----
from framework.federated.ByzEF21MProx import ByzEF21MProx

# ---- 数据集 & 模型 ----
from model import Linear, ResNet, MLP, CNN
from datasets import MnistDataset, FashionMnistDataset, Cifar10Dataset
from utils.dataset import split_iid
from matplotlib.ticker import MultipleLocator


# =====================================================================
#  Section 1: 向量工具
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
#  Section 2: 鲁棒聚合器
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
    G = torch.stack(vec_list, dim=0)
    return G.median(dim=0).values


@torch.no_grad()
def coordinate_wise_trimmed_mean_torch(vec_list, trim_num=None):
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
#  Section 3: 拜占庭攻击
# =====================================================================
@torch.no_grad()
def apply_byzantine_attack(recv, msg_key, attack_type, attack_num):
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
            for k in range(f):
                recv[k][msg_key] = -0.1 * honest_mean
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
#  Section 4: ExtendedRobustMixin + Byz-EF21-MPROX 扩展子类
# =====================================================================
class ExtendedRobustMixin:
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
#  Section 5: 数据集 / 模型 工厂
# =====================================================================
ATTACK_MAP = {"SF": "sign_flip", "IPM": "ipm", "LF": "label_flip", "ALIE": "alie"}
AGG_MAP = {"RFA": "rfa", "CWMed": "cwmed", "CWTM": "cwtm"}


def create_dataset(name, ceil_train, ceil_test):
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
        ds = MnistDataset(ceil=ceil_train,
                          transform=transforms.Compose([transforms.ToTensor(), lambda x: x.view(-1)]))
        ts = MnistDataset(train=False, ceil=ceil_test,
                          transform=transforms.Compose([transforms.ToTensor(), lambda x: x.view(-1)]))
        info = {"in_channels": 1, "num_classes": 10, "input_size": 28 * 28}
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return ds, ts, info


def create_model(name, info):
    if name == "cnn":
        return CNN(in_channels=info["in_channels"], num_classes=info["num_classes"], model_path=None)
    elif name == "resnet":
        return ResNet(in_channels=info["in_channels"], num_classes=info["num_classes"],
                      layer_num=18, model_path=None)
    elif name == "mlp":
        return MLP(input_size=info["input_size"], output_size=info["num_classes"], model_path=None)
    elif name == "linear":
        return Linear(input_size=info["input_size"], output_size=info["num_classes"], model_path=None)
    else:
        raise ValueError(f"Unknown model: {name}")


# =====================================================================
#  Section 6: 生成 config
# =====================================================================
def make_mprox_config(agg_key, atk_key, batch_size, attack_num):
    """为 Byz-EF21-MPROX 生成 config"""
    return {
        "batch_size": batch_size,
        "byzantine_attack": True,
        "attack_num": attack_num,
        "attack_type": ATTACK_MAP[atk_key],
        "robust_agg": AGG_MAP[agg_key],
        "assumed_byz": attack_num,
        "gamma": 0.01,
        "beta": 0.1,
        "compress_method": "topk",
        "compress_ratio": 0.1,
        "prox_type": "l1",
        "prox_lam": 1e-3,
        "krum_multi": 4,
    }


# =====================================================================
#  Section 7: 工具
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


def run_single(config, epoch_num, client_num,
               client_dataset_list, test_dataset, model, device, seed):
    """运行单次 Byz-EF21-MPROX 实验"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_copy = copy.deepcopy(model)

    fl = ByzEF21MProx_Ext(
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
    return convert_record(fl.record_data)


# =====================================================================
#  Section 8: 主实验运行器
# =====================================================================
def run_experiments(args):
    out = args.out
    os.makedirs(out, exist_ok=True)

    # 数据集
    ds_name = args.dataset
    if args.model in ("linear", "mlp") and ds_name in ("mnist", "fashion_mnist"):
        ds_name = "mnist_flat" if ds_name == "mnist" else ds_name

    print(f"创建数据集: {args.dataset} (ceil_train={args.data_ceil}, ceil_test={args.test_ceil})")
    ds, ts, info = create_dataset(ds_name, args.data_ceil, args.test_ceil)
    client_dataset_list = split_iid(ds, args.clients)
    print(f"数据集大小: train={len(ds)}, test={len(ts)}, 每客户端≈{len(ds) // args.clients}")

    # 模型
    print(f"模型: {args.model}")
    base_model = create_model(args.model, info)
    print(f"模型参数量: {sum(p.numel() for p in base_model.parameters()):,}")

    # 设备
    if args.gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"设备: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("设备: CPU")

    # 实验维度
    batch_sizes = args.batch_sizes
    aggregators = ["RFA", "CWMed", "CWTM"]
    attacks = ["SF", "IPM", "LF", "ALIE"]
    seeds = [42,43,44]
    # , "CWMed", "CWTM"
    # , "IPM", "LF", "ALIE"
    # 用 "bs=X" 作为类似"方法名"的 key，方便复用画图代码
    bs_labels = [f"bs={bs}" for bs in batch_sizes]



    exp_config = {
        "dataset": args.dataset,
        "model": args.model,
        "epochs": args.epochs,
        "clients": args.clients,
        "attack_num": args.attack_num,
        "data_ceil": args.data_ceil,
        "test_ceil": args.test_ceil,
        "aggregators": aggregators,
        "attacks": attacks,
        "seeds": seeds,
        "batch_sizes": batch_sizes,
        "methods": bs_labels,       # 画图代码复用: "methods" = batch_size labels
    }

    total_runs = len(batch_sizes) * len(aggregators) * len(attacks) * len(seeds)
    print(f"\n实验规模: {len(batch_sizes)} batch_sizes × {len(aggregators)} 聚合器 × "
          f"{len(attacks)} 攻击 × {len(seeds)} 种子 = {total_runs} 次训练")
    print(f"每次训练: {args.epochs} 轮 × {args.clients} 客户端")
    print(f"Batch sizes: {batch_sizes}\n")

    # checkpoint
    json_path = os.path.join(out, "batchsize_ablation_results.json")
    raw_data = {}
    if os.path.exists(json_path) and not args.force:
        print(f"发现已有结果，将跳过已完成的实验: {json_path}")
        with open(json_path, "r") as f:
            old = json.load(f)
        raw_data = old.get("raw_data", {})

    # 运行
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

                for bs in batch_sizes:
                    bs_key = f"bs={bs}"
                    done_count += 1

                    if bs_key in raw_data[seed_key][combo_key]:
                        print(f"  [{done_count}/{total_runs}] seed={seed} "
                              f"{agg_name}|{atk_name} {bs_key} — 已完成，跳过")
                        continue

                    print(f"  [{done_count}/{total_runs}] seed={seed} "
                          f"{agg_name}|{atk_name} {bs_key}", end=" ... ", flush=True)

                    config = make_mprox_config(agg_name, atk_name, bs, args.attack_num)

                    t0 = time.time()
                    try:
                        record = run_single(
                            config, args.epochs, args.clients,
                            client_dataset_list, ts, base_model, device, seed)

                        raw_data[seed_key][combo_key][bs_key] = {
                            "train_loss": record.get("epoch_train_loss", []),
                            "test_loss":  record.get("epoch_test_loss", []),
                            "test_acc":   record.get("epoch_test_score", []),
                        }
                        elapsed = time.time() - t0
                        tl = raw_data[seed_key][combo_key][bs_key]["test_loss"]
                        ta = raw_data[seed_key][combo_key][bs_key]["test_acc"]
                        final_loss = tl[-1] if tl else float('nan')
                        final_acc = ta[-1] if ta else float('nan')
                        print(f"done ({elapsed:.0f}s) loss={final_loss:.4f} acc={final_acc:.4f}")

                    except Exception as e:
                        print(f"ERROR: {e}")
                        import traceback
                        traceback.print_exc()
                        continue

                # checkpoint
                _save_checkpoint(json_path, exp_config, raw_data, bs_labels)

    # 计算平均
    avg = _compute_averages(raw_data, bs_labels, aggregators, attacks, seeds)

    save_obj = {
        "config": exp_config,
        "methods": bs_labels,
        "raw_data": raw_data,
        "averaged": avg,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)
    print(f"\n[数据已保存: {json_path}]")

    return save_obj


def _save_checkpoint(json_path, config, raw_data, methods):
    save_obj = {
        "config": config,
        "methods": methods,
        "raw_data": raw_data,
        "averaged": {},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)


def _compute_averages(raw_data, methods, aggregators, attacks, seeds):
    avg = {}
    for agg_name in aggregators:
        for atk_name in attacks:
            combo_key = f"{agg_name}|{atk_name}"
            avg[combo_key] = {}

            for method in methods:
                runs_tl, runs_ta, runs_train = [], [], []

                for seed in seeds:
                    entry = raw_data.get(str(seed), {}).get(combo_key, {}).get(method, {})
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
                tr_arr = (np.array([r[:min_len] for r in runs_train])
                          if runs_train and runs_train[0] else np.array([[]]))
                n_s = len(runs_tl)

                avg[combo_key][method] = {
                    "test_loss":     np.mean(tl_arr, 0).tolist(),
                    "test_loss_std": (np.std(tl_arr, 0) / max(1, np.sqrt(n_s))).tolist(),
                    "test_acc":      np.mean(ta_arr, 0).tolist(),
                    "test_acc_std":  (np.std(ta_arr, 0) / max(1, np.sqrt(n_s))).tolist(),
                    "train_loss":    np.mean(tr_arr, 0).tolist() if tr_arr.size > 1 else [],
                    "train_loss_std": (np.std(tr_arr, 0) / max(1, np.sqrt(n_s))).tolist() if tr_arr.size > 1 else [],
                }
    return avg


# =====================================================================
#  Section 9: 画图
# =====================================================================
def plot_results(json_path, out_dir):
    """从 JSON 读取数据并画图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    with open(json_path, "r") as f:
        data = json.load(f)

    config = data["config"]
    methods = data["methods"]      # ["bs=1", "bs=8", "bs=32", "bs=128"]

    def display_label(m):
        return m.replace("bs=", "b=")

    avg = data["averaged"]
    aggregators = config["aggregators"]
    attacks = config["attacks"]

    # 颜色: batch size 从小到大，颜色从浅到深
    COLORS = {
        "bs=1":   "#e41a1c",
        "bs=8":   "#377eb8",
        "bs=32":  "#4daf4a",
        "bs=128": "#984ea3",
    }
    # 如果用户自定义了 batch_sizes，动态生成颜色
    import matplotlib.cm as cm
    if methods[0] not in COLORS:
        cmap = cm.get_cmap("tab10", len(methods))
        COLORS = {m: matplotlib.colors.rgb2hex(cmap(i)) for i, m in enumerate(methods)}

    AGG_DISPLAY = {"RFA": "RFA", "CWMed": "CWMed", "CWTM": "CWTM"}
    ATK_DISPLAY = {"SF": "SF", "IPM"
                   "LF": "LF", "ALIE": "ALIE"}

    def _plot_grid(metric, ylabel, filename, ylim=None):
        n_rows = len(aggregators)
        n_cols = len(attacks)
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(5.5 * n_cols, 4.2 * n_rows),
                                 squeeze=False)


        for i, agg in enumerate(aggregators):
            for j, atk in enumerate(attacks):
                ax = axes[i][j]
                combo = f"{agg}|{atk}"

                for m in methods:
                    entry = avg.get(combo, {}).get(m, {})
                    y = entry.get(metric, [])
                    y_std = entry.get(f"{metric}_std", [])
                    if not y:
                        continue

                    y = np.array(y, dtype=float)
                    x = np.arange(len(y))
                    color = COLORS.get(m, "gray")

                    ax.plot(x, y, color=color, linewidth=2.0, label=display_label(m))

                    if y_std:
                        y_std = np.array(y_std[:len(y)], dtype=float)
                        ax.fill_between(x, y - y_std, y + y_std,
                                        color=color, alpha=0.15)

                agg_d = AGG_DISPLAY.get(agg, agg)
                atk_d = ATK_DISPLAY.get(atk, atk)
                ax.set_title(f"{agg_d}  |  {atk_d}", fontsize=22, fontweight="bold")

                if i == n_rows - 1:
                    ax.set_xlabel("Round", fontsize=22, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(ylabel, fontsize=22, fontweight="bold")

                if ylim is not None:
                    ax.set_ylim(ylim)

                ax.tick_params(axis='both', labelsize=22)
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontweight('bold')
                ax.grid(True, alpha=0.25)
                if "loss" in metric:
                    ax.set_ylim(0, 3.0)
                if "acc" in metric:
                    ax.set_ylim(0, 1.0)

                ax.xaxis.set_major_locator(MultipleLocator(250))

                if "acc" in metric:
                    ax.yaxis.set_major_locator(MultipleLocator(0.2))
                elif "loss" in metric:
                    ax.yaxis.set_major_locator(MultipleLocator(0.5))

        # 图例（底部水平排列）
        handles = [Line2D([0], [0], color=COLORS.get(m, "gray"), lw=2, label=display_label(m))
                   for m in methods]
        plt.tight_layout(rect=[0, 0.07, 1, 1], h_pad=5.0)
        fig.legend(handles=handles, loc="lower center",
                   ncol=len(methods), frameon=False,
                   bbox_to_anchor=(0.5, 0),
                   prop={'size': 22, 'weight': 'bold'})

        save_path = os.path.join(out_dir, filename)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  已保存: {save_path}")

    os.makedirs(out_dir, exist_ok=True)

    print("\n绘制 Test Accuracy ...")
    _plot_grid("test_acc", "Test Accuracy", "bs_ablation_test_acc.png")

    print("绘制 Test Loss ...")
    _plot_grid("test_loss", "Test Loss", "bs_ablation_test_loss.png")

    print("绘制 Train Loss ...")
    _plot_grid("train_loss", "Train Loss", "bs_ablation_train_loss.png", ylim=(0, 3))

    print(f"\n画图完成！所有图片在: {out_dir}/")


# =====================================================================
#  Section 10: 入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Byz-EF21-MPROX Batch Size 消融实验")

    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "fashion_mnist", "cifar10"])
    parser.add_argument("--model", type=str, default="linear",
                        choices=["cnn", "resnet", "mlp", "linear"])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--attack_num", type=int, default=9)
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1,8,32,128],
                        help="要测试的 batch size 列表 (默认: 1 8 32 128)")
    parser.add_argument("--data_ceil", type=int, default=10000)
    parser.add_argument("--test_ceil", type=int, default=1000)
    parser.add_argument("--gpu", action="store_true", default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="runs_bs_ablation")
    parser.add_argument("--plot_only", action="store_true",
                        help="只画图，不训练")
    parser.add_argument("--force", action="store_true",
                        help="强制重跑，忽略 checkpoint")
    parser.add_argument("--quick", action="store_true",
                        help="快速测试 (50 轮)")

    args = parser.parse_args()

    if args.cpu:
        args.gpu = False
    if args.quick:
        args.epochs = 50
        args.data_ceil = 2000
        args.test_ceil = 500
        print(">>> 快速测试模式: epochs=50, data=2000, test=500")

    print("=" * 70)
    print("  Byz-EF21-MPROX Batch Size 消融实验")
    print("=" * 70)
    print(f"  数据集:       {args.dataset}")
    print(f"  模型:         {args.model}")
    print(f"  轮次:         {args.epochs}")
    print(f"  客户端:       {args.clients}")
    print(f"  拜占庭数:     {args.attack_num}")
    print(f"  Batch sizes:  {args.batch_sizes}")
    print(f"  输出目录:     {args.out}")
    print("=" * 70)

    json_path = os.path.join(args.out, "batchsize_ablation_results.json")

    if args.plot_only:
        if not os.path.exists(json_path):
            print(f"错误: 找不到 {json_path}，请先训练。")
            sys.exit(1)
        plot_results(json_path, os.path.join(args.out, "figures"))
        return

    run_experiments(args)
    plot_results(json_path, os.path.join(args.out, "figures"))

    print("\n" + "=" * 70)
    print("全部完成！")
    print(f"结果: {json_path}")
    print(f"图片: {os.path.join(args.out, 'figures')}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

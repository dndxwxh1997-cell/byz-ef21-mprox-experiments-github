"""
plot_comparison.py
------------------
读取 experiment_results.json 并生成 3×4 网格对比图。

用法:
    # 默认绘图 (test_acc)
    python plot_comparison.py

    # 指定输入文件
    python plot_comparison.py --input results/exp1/experiment_results.json

    # 绘制不同指标
    python plot_comparison.py --metric test_loss
    python plot_comparison.py --metric train_loss
    python plot_comparison.py --metric test_acc

    # 自定义输出目录
    python plot_comparison.py --out figures/

    # 同时绘制所有指标
    python plot_comparison.py --all_metrics
"""

import argparse
import json
import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC',
                                    'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# =====================================================================
#  方法样式
# =====================================================================
METHOD_STYLES = {
    "BR-CSGD":         {"color": "#1f77b4", "ls": "-", "lw": 1.3, "marker": None},
    "BR-DIANA":         {"color": "#ff7f0e", "ls": "-", "lw": 1.3, "marker": None},
    "Byz-VR-MARINA":    {"color": "#2ca02c", "ls": "-", "lw": 1.3, "marker": None},
    "Byz-EF21-SGDM":    {"color": "#d62728", "ls": "-", "lw": 2.0, "marker": None},
    "Byz-EF21-MPROX":   {"color": "#9467bd", "ls": "-", "lw": 2.5, "marker": None},
}

# 聚合器全称
AGG_NAMES = {
    "RFA":   "几何中位数 (RFA)",
    "CWMed": "逐坐标中位数 (CWMed)",
    "CWTM":  "逐坐标裁剪均值 (CWTM)",
}

# 攻击全称
ATK_NAMES = {
    "SF":   "符号翻转 (SF)",
    "IPM":  "内积操纵 (IPM, ε=0.1)",
    "LF":   "标签翻转 (LF)",
    "ALIE": "微小偏移 (ALIE)",
}

# 指标显示名
METRIC_LABELS = {
    "test_loss":  "测试损失",
    "test_acc":   "测试准确率",
    "train_loss": "训练损失",
}


# =====================================================================
#  加载数据
# =====================================================================
def load_results(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# =====================================================================
#  3×4 网格图
# =====================================================================
def plot_grid(avg, methods, config, metric="test_acc", out_dir="runs",
              suffix=""):
    """
    绘制 3×4 网格对比图 (3 聚合器 × 4 攻击)。

    参数:
        avg: 平均数据 dict
        methods: 方法名列表
        config: 实验配置 dict
        metric: 绘制哪个指标 ("test_loss", "test_acc", "train_loss")
        out_dir: 输出目录
        suffix: 文件名后缀
    """
    aggregators = config["aggregators"]
    attacks = config["attacks"]
    n_agg = len(aggregators)
    n_atk = len(attacks)

    fig, axes = plt.subplots(n_agg, n_atk, figsize=(5.5 * n_atk, 4.2 * n_agg),
                             squeeze=False)

    std_key = f"{metric}_std"
    y_label = METRIC_LABELS.get(metric, metric)

    for row, agg_name in enumerate(aggregators):
        for col, atk_name in enumerate(attacks):
            ax = axes[row, col]
            combo_key = f"{agg_name}|{atk_name}"
            combo_data = avg.get(combo_key, {})

            has_data = False
            for m_name in methods:
                m_data = combo_data.get(m_name, {})
                vals = np.array(m_data.get(metric, []))
                if len(vals) == 0:
                    continue
                has_data = True

                epochs = np.arange(1, len(vals) + 1)
                stds = np.array(m_data.get(std_key, []))
                sty = METHOD_STYLES.get(m_name, {"color": "gray", "ls": "-", "lw": 1.0})

                ax.plot(epochs, vals,
                        color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                        label=m_name)

                if len(stds) == len(vals):
                    ax.fill_between(epochs, vals - stds, vals + stds,
                                    alpha=0.1, color=sty["color"])

            # 标题和标签
            agg_disp = AGG_NAMES.get(agg_name, agg_name)
            atk_disp = ATK_NAMES.get(atk_name, atk_name)
            ax.set_title(f"{agg_disp}  |  {atk_disp}", fontsize=10, fontweight="bold")

            if row == n_agg - 1:
                ax.set_xlabel("通信轮数", fontsize=9)
            if col == 0:
                ax.set_ylabel(y_label, fontsize=10)

            ax.grid(True, alpha=0.25)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))

            if not has_data:
                ax.text(0.5, 0.5, "无数据", ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')

    # 模型名映射
    MODEL_NAMES_CN = {"linear": "Linear", "cnn": "CNN", "resnet": "ResNet", "mlp": "MLP"}
    DS_NAMES_CN = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}

    ds_name = DS_NAMES_CN.get(config.get("dataset", "?"), config.get("dataset", "?"))
    model_name = MODEL_NAMES_CN.get(config.get("model", "?"), config.get("model", "?"))
    epochs = config.get("epochs", "?")
    clients = config.get("clients", "?")
    atk_num = config.get("attack_num", "?")

    fig.suptitle(
        f"Byz-EF21-MPROX 与基线方法对比 — {y_label}\n"
        f"数据集={ds_name}，模型={model_name}，"
        f"{clients} 个工作节点（{atk_num} 个拜占庭），{epochs} 轮通信",
        fontsize=13, fontweight="bold", y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 在组图下方添加统一图例
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="lower center",
               bbox_to_anchor=(0.5, -0.05),
               ncol=len(methods),
               fontsize=13,
               frameon=True,
               framealpha=0.9,
               edgecolor="gray",
               handlelength=3.0,
               columnspacing=3.0)

    fn = f"comparison_{metric}{suffix}.png"
    fig_path = os.path.join(out_dir, fn)
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    print(f"[已保存] {fig_path}")

    try:
        plt.show()
    except Exception:
        pass
    plt.close()


# =====================================================================
#  结果表
# =====================================================================
def print_result_table(avg, methods, config, metric="test_acc"):
    """打印最终指标的对比表"""
    aggregators = config["aggregators"]
    attacks = config["attacks"]
    y_label = METRIC_LABELS.get(metric, metric)

    # 对于 acc，越大越好；对于 loss，越小越好
    higher_better = "acc" in metric

    print(f"\n{'='*95}")
    print(f"Final {y_label} ({'higher' if higher_better else 'lower'} is better):")
    print(f"{'='*95}")

    hdr = f"{'Agg':<7} {'Atk':<6}"
    for m in methods:
        hdr += f" {m:>16}"
    print(hdr)
    print("-" * 95)

    wins = {m: 0 for m in methods}

    for agg_name in aggregators:
        for atk_name in attacks:
            combo_key = f"{agg_name}|{atk_name}"
            combo_data = avg.get(combo_key, {})
            vals = {}
            for m in methods:
                arr = combo_data.get(m, {}).get(metric, [])
                vals[m] = arr[-1] if arr else float('nan')

            valid_vals = {k: v for k, v in vals.items() if not np.isnan(v)}
            if valid_vals:
                if higher_better:
                    best = max(valid_vals.values())
                else:
                    best = min(valid_vals.values())
            else:
                best = float('nan')

            row = f"{agg_name:<7} {atk_name:<6}"
            for m in methods:
                v = vals[m]
                if np.isnan(v):
                    row += f" {'N/A':>16}"
                else:
                    mark = " *" if abs(v - best) < 1e-4 else "  "
                    row += f" {v:>14.4f}{mark}"
                    if abs(v - best) < 1e-4:
                        wins[m] += 1
            print(row)

    print("-" * 95)
    print(f"Win count (best final {y_label}):")
    for m in methods:
        print(f"  {m:<20}: {wins[m]}")
    print("=" * 95)


# =====================================================================
#  额外图: 方法级别的汇总 (每种方法在所有 agg×atk 下的平均表现)
# =====================================================================
def plot_method_summary(avg, methods, config, metric="test_acc", out_dir="runs"):
    """绘制每种方法在所有设定下的平均表现 (一张总图)"""
    aggregators = config["aggregators"]
    attacks = config["attacks"]
    y_label = METRIC_LABELS.get(metric, metric)

    fig, ax = plt.subplots(figsize=(10, 6))

    for m_name in methods:
        all_curves = []
        for agg in aggregators:
            for atk in attacks:
                combo_key = f"{agg}|{atk}"
                arr = avg.get(combo_key, {}).get(m_name, {}).get(metric, [])
                if arr:
                    all_curves.append(np.array(arr))

        if not all_curves:
            continue

        min_len = min(len(c) for c in all_curves)
        stacked = np.array([c[:min_len] for c in all_curves])
        mean_curve = stacked.mean(axis=0)
        std_curve = stacked.std(axis=0)
        epochs = np.arange(1, min_len + 1)

        sty = METHOD_STYLES.get(m_name, {"color": "gray", "ls": "-", "lw": 1.0})
        ax.plot(epochs, mean_curve, color=sty["color"], ls=sty["ls"],
                lw=sty["lw"], label=m_name)
        ax.fill_between(epochs, mean_curve - std_curve, mean_curve + std_curve,
                        alpha=0.08, color=sty["color"])

    ax.set_xlabel("通信轮数", fontsize=12)
    ax.set_ylabel(f"平均{y_label}", fontsize=12)
    ax.set_title(f"所有聚合器与攻击下的平均{y_label}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fn = f"comparison_summary_{metric}.png"
    fig_path = os.path.join(out_dir, fn)
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    print(f"[已保存] {fig_path}")
    plt.close()


# =====================================================================
#  入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="绘制 5 方法对比图 (3×4 网格)")
    parser.add_argument("--input", type=str, default="runs/experiment_results.json",
                        help="实验结果 JSON 文件路径")
    parser.add_argument("--metric", type=str, default="test_acc",
                        choices=["test_loss", "test_acc", "train_loss"],
                        help="绘图指标 (默认: test_acc)")
    parser.add_argument("--out", type=str, default=None,
                        help="输出目录 (默认: 与 JSON 文件同目录)")
    parser.add_argument("--all_metrics", action="store_true",
                        help="同时绘制所有指标 (test_loss, test_acc, train_loss)")
    args = parser.parse_args()

    # 加载数据
    if not os.path.exists(args.input):
        print(f"错误: 找不到 {args.input}")
        print("请先运行: python train_comparison.py")
        sys.exit(1)

    print(f"加载数据: {args.input}")
    data = load_results(args.input)

    config = data["config"]
    methods = data["methods"]
    avg = data.get("averaged", {})

    if not avg:
        print("错误: JSON 中没有 averaged 数据，可能实验尚未完成。")
        sys.exit(1)

    # 输出目录
    out_dir = args.out or os.path.dirname(args.input) or "runs"
    os.makedirs(out_dir, exist_ok=True)

    print(f"输出目录: {out_dir}")
    print(f"方法: {methods}")
    print(f"聚合器: {config['aggregators']}")
    print(f"攻击: {config['attacks']}")
    print()

    # 绘图
    if args.all_metrics:
        for metric in ["test_acc", "test_loss", "train_loss"]:
            print(f"\n>>> 绘制 {metric}:")
            plot_grid(avg, methods, config, metric=metric, out_dir=out_dir)
            print_result_table(avg, methods, config, metric=metric)
            plot_method_summary(avg, methods, config, metric=metric, out_dir=out_dir)
    else:
        plot_grid(avg, methods, config, metric=args.metric, out_dir=out_dir)
        print_result_table(avg, methods, config, metric=args.metric)
        plot_method_summary(avg, methods, config, metric=args.metric, out_dir=out_dir)

    print(f"\n全部绘图完成！输出目录: {out_dir}/")


if __name__ == "__main__":
    main()

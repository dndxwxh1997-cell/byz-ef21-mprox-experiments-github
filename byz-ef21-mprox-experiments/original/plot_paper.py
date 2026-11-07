"""
plot_paper.py
-------------
论文级 3×4 网格对比图，大字体、粗线条、行标签。
无需数据即可测试布局（使用 --demo 模式）。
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

# =====================================================================
#  全局字体设置 —— 论文级
# =====================================================================
plt.rcParams.update({
    "font.size":        14,
    "axes.titlesize":   16,
    "axes.labelsize":   15,
    "xtick.labelsize":  13,
    "ytick.labelsize":  13,
    "legend.fontsize":  14,
    "figure.titlesize": 18,
    "font.family":      "serif",
    "mathtext.fontset":  "cm",
})

# =====================================================================
#  方法样式 —— 加粗线条
# =====================================================================
METHOD_STYLES = {
    "BR-CSGD":         {"color": "#1f77b4", "ls": "-",  "lw": 2.0, "marker": None},
    "BR-DIANA":         {"color": "#ff7f0e", "ls": "-",  "lw": 2.0, "marker": None},
    "Byz-VR-MARINA":    {"color": "#2ca02c", "ls": "-",  "lw": 2.0, "marker": None},
    "Byz-EF21-SGDM":    {"color": "#d62728", "ls": "-",  "lw": 2.5, "marker": None},
    "Byz-EF21-MPROX":   {"color": "#9467bd", "ls": "-",  "lw": 2.5, "marker": None},
    "DblMom-StoSign":   {"color": "#8c564b", "ls": "-",  "lw": 2.2, "marker": None},
    "SglMom-StoSign":   {"color": "#17becf", "ls": "-",  "lw": 2.2, "marker": None},
}

# 聚合器全称
AGG_NAMES = {
    "RFA":   "Geo. Median (RFA)",
    "CWMed": "CW Median",
    "CWTM":  "CW Trimmed Mean",
}

# 攻击全称
ATK_NAMES = {
    "SF":   "Sign Flip",
    "IPM":  "IPM (ε=0.1)",
    "LF":   "Label Flip",
    "ALIE": "ALIE",
}

# 指标显示名
METRIC_LABELS = {
    "test_loss":  "Test Loss",
    "test_acc":   "Test Accuracy",
    "train_loss": "Train Loss",
}


# =====================================================================
#  加载数据
# =====================================================================
def load_results(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# =====================================================================
#  3×4 网格图 —— 论文版
# =====================================================================
def plot_grid(avg, methods, config, metric="test_acc", out_dir="runs",
              suffix=""):
    aggregators = config["aggregators"]
    attacks = config["attacks"]
    n_agg = len(aggregators)
    n_atk = len(attacks)

    # 4 行 (攻击) × 3 列 (聚合器)
    fig, axes = plt.subplots(n_atk, n_agg,
                             figsize=(5.5 * n_agg, 3.8 * n_atk),
                             squeeze=False)

    std_key = f"{metric}_std"
    y_label = METRIC_LABELS.get(metric, metric)

    for row, atk_name in enumerate(attacks):
        for col, agg_name in enumerate(aggregators):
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
                sty = METHOD_STYLES.get(m_name,
                                        {"color": "gray", "ls": "-", "lw": 1.5})

                ax.plot(epochs, vals,
                        color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                        label=m_name)

                if len(stds) == len(vals):
                    ax.fill_between(epochs, vals - stds, vals + stds,
                                    alpha=0.10, color=sty["color"])

            # ---------- 列标题（仅第一行显示聚合器名）----------
            agg_disp = AGG_NAMES.get(agg_name, agg_name)
            if row == 0:
                ax.set_title(agg_disp, fontsize=16, fontweight="bold", pad=10)

            # ---------- 行标签（左侧攻击名称）----------
            atk_disp = ATK_NAMES.get(atk_name, atk_name)
            if col == 0:
                ax.set_ylabel(f"{atk_disp}\n\n{y_label}",
                              fontsize=14, fontweight="bold", labelpad=8)
            # ---------- x 轴标签 ----------
            if row == n_atk - 1:
                ax.set_xlabel("Round", fontsize=14, fontweight="bold")
            else:
                ax.set_xticklabels([])

            ax.grid(True, alpha=0.25, linewidth=0.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.tick_params(axis='both', which='major', labelsize=12)

            # 对 loss 类指标裁剪 y 轴
            if "loss" in metric:
                ax.set_ylim(0, 3.0)

            if not has_data:
                ax.text(0.5, 0.5, "No Data", ha='center', va='center',
                        transform=ax.transAxes, fontsize=14, color='gray')

    # ---------- 共享图例 ----------
    handles, labels = [], []
    for ax_row in axes:
        for ax_item in ax_row:
            h, l = ax_item.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break
        if handles:
            break

    plt.tight_layout(rect=[0, 0.06, 1, 1], h_pad=3.0, w_pad=2.0)

    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(labels), 7), fontsize=15, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.01),
               handlelength=2.8, columnspacing=1.8)

    fn = f"comparison_{metric}{suffix}.png"
    fig_path = os.path.join(out_dir, fn)
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"[已保存] {fig_path}")
    plt.close()
    return fig_path


# =====================================================================
#  入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="论文级 3×4 对比图")
    parser.add_argument("--input", type=str, default="runs/experiment_results.json",
                        help="实验结果 JSON 文件路径")
    parser.add_argument("--metric", type=str, default="test_acc",
                        choices=["test_loss", "test_acc", "train_loss"],
                        help="绘图指标 (默认: test_acc)")
    parser.add_argument("--out", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--all_metrics", action="store_true",
                        help="同时绘制所有指标")
    parser.add_argument("--demo", action="store_true",
                        help="使用模拟数据演示布局")
    args = parser.parse_args()

    if args.demo:
        # 生成模拟数据来演示布局
        print("=== DEMO 模式：使用模拟数据 ===")
        aggregators = ["RFA", "CWMed", "CWTM"]
        attacks = ["SF", "IPM", "LF", "ALIE"]
        methods = ["BR-CSGD", "BR-DIANA", "Byz-VR-MARINA",
                    "Byz-EF21-SGDM", "Byz-EF21-MPROX"]
        config = {"aggregators": aggregators, "attacks": attacks}

        np.random.seed(42)
        avg = {}
        for agg in aggregators:
            for atk in attacks:
                combo_key = f"{agg}|{atk}"
                avg[combo_key] = {}
                for m in methods:
                    n_rounds = 1000
                    base = 0.1 + np.random.rand() * 0.1
                    target = 0.65 + np.random.rand() * 0.2
                    rate = 3.0 + np.random.rand() * 5.0
                    curve = target - (target - base) * np.exp(-np.arange(n_rounds) / (n_rounds / rate))
                    noise = np.random.randn(n_rounds) * 0.01
                    curve = np.clip(curve + noise, 0, 1)
                    avg[combo_key][m] = {
                        "test_acc": curve.tolist(),
                        "test_acc_std": (np.ones(n_rounds) * 0.02).tolist(),
                    }

        out_dir = args.out or "/mnt/user-data/outputs"
        os.makedirs(out_dir, exist_ok=True)
        fig_path = plot_grid(avg, methods, config, metric="test_acc",
                             out_dir=out_dir, suffix="_demo")
        return fig_path
    else:
        if not os.path.exists(args.input):
            print(f"错误: 找不到 {args.input}")
            sys.exit(1)

        data = load_results(args.input)
        config = data["config"]
        methods = data["methods"]
        avg = data.get("averaged", {})

        out_dir = args.out or os.path.dirname(args.input) or "runs"
        os.makedirs(out_dir, exist_ok=True)

        metrics_to_plot = ["test_acc", "test_loss", "train_loss"] if args.all_metrics else [args.metric]
        for metric in metrics_to_plot:
            plot_grid(avg, methods, config, metric=metric, out_dir=out_dir)


if __name__ == "__main__":
    main()

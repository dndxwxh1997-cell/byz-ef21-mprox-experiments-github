"""
plot_comparison.py
------------------
从 experiment_results.json 读取数据，绘制 Test Accuracy 和 Train Loss 对比图。

修复问题:
  1. Train Loss 的 y 轴自动裁剪，避免被发散方法拉崩
  2. 发散方法自动检测并标注 "Diverged"
  3. 统一风格，适合论文使用

用法:
    python plot_comparison.py --input runs/experiment_results.json
    python plot_comparison.py --input runs/experiment_results.json --out figures
    python plot_comparison.py --input runs/experiment_results.json --no_diana   # 排除 BR-DIANA
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =====================================================================
#  配置区: 颜色、线型、标签
# =====================================================================

# 方法显示名 → (颜色, 线型, 标记, 线宽)
METHOD_STYLE = {
    "BR-CSGD":        {"color": "#1f77b4", "ls": "-",  "marker": None,  "lw": 1.8, "zorder": 2},
    "BR-DIANA":        {"color": "#ff7f0e", "ls": "--", "marker": None,  "lw": 1.8, "zorder": 2},
    "Byz-VR-MARINA":   {"color": "#2ca02c", "ls": "-.", "marker": None,  "lw": 1.8, "zorder": 3},
    "Byz-EF21-SGDM":   {"color": "#d62728", "ls": "-",  "marker": None,  "lw": 2.0, "zorder": 3},
    "Byz-EF21-MPROX":  {"color": "#9467bd", "ls": "-",  "marker": None,  "lw": 2.5, "zorder": 5},
}

# 聚合器显示名
AGG_DISPLAY = {
    "RFA":   "Geo. Median (RFA)",
    "CWMed": "CW Median",
    "CWTM":  "CW Trimmed Mean",
}

# 攻击显示名
ATK_DISPLAY = {
    "SF":   "Sign Flip",
    "IPM":  r"IPM ($\varepsilon$=0.1)",
    "LF":   "Label Flip",
    "ALIE": "ALIE",
}

# 发散阈值: train loss 超过此值视为发散
DIVERGE_THRESHOLD = 50.0

# train loss 正常范围的 y 轴上限 (自动模式下会基于数据计算，这是兜底上限)
TRAIN_LOSS_YLIM_MAX = 5.0


# =====================================================================
#  工具函数
# =====================================================================

def load_results(path):
    """加载实验结果 JSON"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def detect_diverged(values, threshold=DIVERGE_THRESHOLD):
    """检测序列是否发散 (最大值超阈值 或 含 NaN/Inf)"""
    if not values:
        return True  # 空数据视为未运行
    arr = np.array(values, dtype=float)
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        return True
    if np.max(np.abs(arr)) > threshold:
        return True
    return False


def compute_ylim_for_loss(avg_data, combo_key, methods, threshold=DIVERGE_THRESHOLD):
    """
    对某个 (agg, atk) 组合，计算合理的 y 轴范围。
    只看未发散方法的数据，留 10% margin。
    """
    all_vals = []
    for m in methods:
        entry = avg_data.get(combo_key, {}).get(m, {})
        tl = entry.get("train_loss", [])
        if not tl or detect_diverged(tl, threshold):
            continue
        arr = np.array(tl, dtype=float)
        all_vals.extend(arr.tolist())

    if not all_vals:
        return (0, TRAIN_LOSS_YLIM_MAX)

    ymin = max(0, min(all_vals) * 0.9)
    ymax = max(all_vals) * 1.1
    ymax = min(ymax, TRAIN_LOSS_YLIM_MAX)  # 兜底
    return (ymin, ymax)


def smooth(values, window=5):
    """简单移动平均平滑 (可选)"""
    if len(values) <= window:
        return values
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    # 前面补齐
    pad = len(values) - len(smoothed)
    return np.concatenate([values[:pad], smoothed])


# =====================================================================
#  绘图核心
# =====================================================================

def plot_grid(avg_data, methods, aggregators, attacks, config,
              metric="test_acc", ylabel="Test Accuracy",
              suptitle="", out_path="fig.png",
              ylim_auto=True, ylim_range=None,
              smooth_window=1, exclude_methods=None):
    """
    绘制 (聚合器 × 攻击) 的网格图。

    参数:
        metric:       "test_acc" / "test_loss" / "train_loss"
        ylim_auto:    是否自动计算 y 轴范围 (对 train_loss 很重要)
        ylim_range:   手动指定 (ymin, ymax)，优先级高于 auto
        smooth_window: 平滑窗口 (1=不平滑)
        exclude_methods: 排除的方法列表
    """
    if exclude_methods is None:
        exclude_methods = []

    plot_methods = [m for m in methods if m not in exclude_methods]

    n_rows = len(aggregators)
    n_cols = len(attacks)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 3.5 * n_rows),
                             squeeze=False)

    # 控制间距
    fig.subplots_adjust(hspace=0.35, wspace=0.25,
                        top=0.88, bottom=0.08, left=0.06, right=0.96)

    for i, agg in enumerate(aggregators):
        for j, atk in enumerate(attacks):
            ax = axes[i][j]
            combo_key = f"{agg}|{atk}"

            # 自动计算 y 轴范围 (仅对 train_loss)
            if metric == "train_loss" and ylim_auto and ylim_range is None:
                auto_ylim = compute_ylim_for_loss(avg_data, combo_key, plot_methods)
            else:
                auto_ylim = None

            diverged_list = []

            for method in plot_methods:
                entry = avg_data.get(combo_key, {}).get(method, {})
                y = entry.get(metric, [])
                y_std = entry.get(f"{metric}_std", [])

                style = METHOD_STYLE.get(method, {
                    "color": "gray", "ls": "-", "marker": None, "lw": 1.5, "zorder": 1
                })

                if not y:
                    diverged_list.append(method)
                    continue

                y = np.array(y, dtype=float)
                x = np.arange(len(y))

                # 检测发散
                if metric == "train_loss" and detect_diverged(y.tolist()):
                    diverged_list.append(method)
                    continue

                # 平滑
                if smooth_window > 1:
                    y = smooth(y, smooth_window)

                # 画曲线
                ax.plot(x, y,
                        color=style["color"],
                        linestyle=style["ls"],
                        linewidth=style["lw"],
                        zorder=style["zorder"],
                        label=method)

                # 置信区间
                if y_std:
                    y_std = np.array(y_std[:len(y)], dtype=float)
                    if smooth_window > 1:
                        y_std = smooth(y_std, smooth_window)
                    ax.fill_between(x, y - y_std, y + y_std,
                                    color=style["color"], alpha=0.15,
                                    zorder=style["zorder"] - 1)

            # 标注发散方法
            if diverged_list:
                text = "Diverged: " + ", ".join(diverged_list)
                ax.text(0.02, 0.97, text,
                        transform=ax.transAxes,
                        fontsize=6.5, color="red",
                        verticalalignment="top",
                        bbox=dict(boxstyle="round,pad=0.2",
                                  facecolor="lightyellow", edgecolor="red",
                                  alpha=0.8))

            # 设置 y 轴范围
            if ylim_range is not None:
                ax.set_ylim(ylim_range)
            elif auto_ylim is not None:
                ax.set_ylim(auto_ylim)

            # 标题
            agg_disp = AGG_DISPLAY.get(agg, agg)
            atk_disp = ATK_DISPLAY.get(atk, atk)
            ax.set_title(f"{agg_disp}  |  {atk_disp}", fontsize=9, fontweight="bold")

            # 轴标签
            if i == n_rows - 1:
                ax.set_xlabel("Round", fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)

            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3, linewidth=0.5)

    # 全局标题
    dataset = config.get("dataset", "?")
    model = config.get("model", "?")
    clients = config.get("clients", "?")
    byz = config.get("attack_num", "?")
    epochs = config.get("epochs", "?")

    if not suptitle:
        suptitle = (f"Byz-EF21-MPROX vs Baselines — {ylabel}\n"
                    f"Dataset={dataset}, Model={model}, "
                    f"{clients} workers ({byz} Byzantine), {epochs} rounds")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.97)

    # 全局图例
    legend_handles = []
    for method in plot_methods:
        style = METHOD_STYLE.get(method, {"color": "gray", "ls": "-", "lw": 1.5})
        handle = Line2D([0], [0],
                        color=style["color"],
                        linestyle=style["ls"],
                        linewidth=style["lw"],
                        label=method)
        legend_handles.append(handle)

    fig.legend(handles=legend_handles,
               loc="upper right",
               bbox_to_anchor=(0.99, 0.95),
               fontsize=8,
               framealpha=0.9,
               edgecolor="gray")

    # 保存
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out_path}")


def plot_final_bar(avg_data, methods, aggregators, attacks, config,
                   metric="test_acc", ylabel="Final Test Accuracy",
                   out_path="fig_bar.png", exclude_methods=None):
    """
    绘制最终指标的柱状图汇总。
    每个 (agg, atk) 组合一组柱子。
    """
    if exclude_methods is None:
        exclude_methods = []
    plot_methods = [m for m in methods if m not in exclude_methods]

    combos = []
    for agg in aggregators:
        for atk in attacks:
            combos.append(f"{agg}|{atk}")

    n_combos = len(combos)
    n_methods = len(plot_methods)
    bar_width = 0.8 / n_methods
    x = np.arange(n_combos)

    fig, ax = plt.subplots(figsize=(max(8, n_combos * 1.5), 5))

    for k, method in enumerate(plot_methods):
        vals = []
        for combo in combos:
            entry = avg_data.get(combo, {}).get(method, {})
            series = entry.get(metric, [])
            if series:
                vals.append(series[-1])  # 取最后一个 epoch 的值
            else:
                vals.append(0)

        style = METHOD_STYLE.get(method, {"color": "gray"})
        offset = (k - n_methods / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, vals, bar_width * 0.9,
                      color=style["color"], label=method, alpha=0.85,
                      edgecolor="white", linewidth=0.5)

        # 在柱顶标注数值
        for bar, val in zip(bars, vals):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=6)

    # x 轴标签
    display_labels = []
    for combo in combos:
        agg, atk = combo.split("|")
        agg_d = AGG_DISPLAY.get(agg, agg)
        atk_d = ATK_DISPLAY.get(atk, atk)
        display_labels.append(f"{agg_d}\n{atk_d}")

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"Final {ylabel} at Epoch {config.get('epochs', '?')}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0 if "acc" in metric else None)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out_path}")


# =====================================================================
#  主入口
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="绘制实验对比图")
    parser.add_argument("--input", type=str, default="runs/experiment_results.json",
                        help="实验结果 JSON 路径")
    parser.add_argument("--out", type=str, default="figures",
                        help="输出图片目录")
    parser.add_argument("--no_diana", action="store_true",
                        help="排除 BR-DIANA (发散时推荐)")
    parser.add_argument("--smooth", type=int, default=1,
                        help="平滑窗口大小 (1=不平滑, 推荐5-10)")
    parser.add_argument("--train_loss_ymax", type=float, default=5.0,
                        help="Train Loss y 轴上限 (默认 5.0)")
    parser.add_argument("--dpi", type=int, default=200,
                        help="图片 DPI")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 更新全局配置
    global TRAIN_LOSS_YLIM_MAX
    TRAIN_LOSS_YLIM_MAX = args.train_loss_ymax

    # 加载数据
    print(f"加载数据: {args.input}")
    data = load_results(args.input)
    config = data.get("config", {})
    methods = data.get("methods", [])
    avg = data.get("averaged", {})

    if not avg:
        print("错误: averaged 数据为空，请确认实验已完成。")
        return

    aggregators = config.get("aggregators", ["RFA", "CWMed", "CWTM"])
    attacks = config.get("attacks", ["SF", "IPM", "LF", "ALIE"])

    exclude = []
    if args.no_diana:
        exclude.append("BR-DIANA")

    print(f"方法: {methods}")
    print(f"聚合器: {aggregators}")
    print(f"攻击: {attacks}")
    if exclude:
        print(f"排除: {exclude}")

    # ---- 1. Test Accuracy 曲线图 ----
    print("\n绘制 Test Accuracy ...")
    plot_grid(
        avg_data=avg,
        methods=methods,
        aggregators=aggregators,
        attacks=attacks,
        config=config,
        metric="test_acc",
        ylabel="Test Accuracy",
        out_path=os.path.join(args.out, "test_accuracy.png"),
        smooth_window=args.smooth,
        exclude_methods=exclude,
    )

    # ---- 2. Test Loss 曲线图 ----
    print("绘制 Test Loss ...")
    plot_grid(
        avg_data=avg,
        methods=methods,
        aggregators=aggregators,
        attacks=attacks,
        config=config,
        metric="test_loss",
        ylabel="Test Loss",
        out_path=os.path.join(args.out, "test_loss.png"),
        ylim_auto=True,
        smooth_window=args.smooth,
        exclude_methods=exclude,
    )

    # ---- 3. Train Loss 曲线图 (自动裁剪 y 轴) ----
    print("绘制 Train Loss (自动裁剪 y 轴) ...")
    plot_grid(
        avg_data=avg,
        methods=methods,
        aggregators=aggregators,
        attacks=attacks,
        config=config,
        metric="train_loss",
        ylabel="Train Loss",
        out_path=os.path.join(args.out, "train_loss.png"),
        ylim_auto=True,
        smooth_window=args.smooth,
        exclude_methods=exclude,
    )

    # ---- 4. Final Accuracy 柱状图 ----
    print("绘制 Final Accuracy 柱状图 ...")
    plot_final_bar(
        avg_data=avg,
        methods=methods,
        aggregators=aggregators,
        attacks=attacks,
        config=config,
        metric="test_acc",
        ylabel="Test Accuracy",
        out_path=os.path.join(args.out, "final_accuracy_bar.png"),
        exclude_methods=exclude,
    )

    print(f"\n全部完成！图片保存在: {args.out}/")


if __name__ == "__main__":
    main()

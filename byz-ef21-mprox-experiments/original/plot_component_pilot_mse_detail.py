"""Supplemental full-range estimator MSE and paired-difference plot; no training."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError("Complete pilot and final runs are required")
    protocol = data["protocol"]
    seeds, rounds = protocol["final_seeds"], protocol["final_diagnostic_rounds"]
    matrices = {}
    for variant in data["variants"]:
        rows = []
        for seed in seeds:
            run = data["final_runs"][str(seed)][variant]
            if run["status"] != "complete" or [r["round"] for r in run["grad_diagnostics"]] != rounds:
                raise ValueError("Incomplete gradient diagnostics")
            rows.append([r["estimator_mse"] for r in run["grad_diagnostics"]])
        matrices[variant] = np.asarray(rows, dtype=float)
        if not np.all(np.isfinite(matrices[variant])) or not np.all(matrices[variant] > 0):
            raise ValueError("Log-scale MSE requires positive finite measured values")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    styles = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    try:
        for (variant, label), color, style in zip(data["variants"].items(), colors, styles):
            values = matrices[variant]
            for panel, matrix in enumerate((values, values - matrices["full"])):
                mean, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
                lower, upper = mean - sd, mean + sd
                if panel == 0 and not np.all(lower > 0):
                    raise ValueError("Unclipped sample-SD band is not positive for log scale")
                axes[panel].plot(rounds, mean, color=color, linestyle=style,
                                 marker="o", markersize=3, label=label)
                axes[panel].fill_between(rounds, lower, upper, color=color, alpha=0.15)
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Estimator MSE per coordinate (log scale)")
        axes[0].set_title("(a) Full measured range")
        axes[1].axhline(0, color="black", linewidth=0.7)
        axes[1].set_ylabel("Paired estimator MSE difference (variant - Full)")
        axes[1].set_title("(b) Paired differences, full measured range")
        axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        for ax in axes:
            ax.set_xlabel("Communication round")
            ax.set_xlim(0, protocol["final_rounds"])
            ax.grid(alpha=0.25)
        title = "Gradient-estimator diagnostics: full local CE gradients, excluding L1"
        if protocol.get("smoke"):
            title = "SMOKE TEST: " + title
        fig.suptitle(title, fontsize=11)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.055),
                   ncol=4, frameon=False, fontsize=9)
        fig.text(0.5, 0.015, "Five paired seeds; mean +/-1 sample SD (ddof=1). "
                 "Paired differences are formed within seed before averaging; no smoothing.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.17, 1, 0.93))
        for extension in ("pdf", "png"):
            target = path.parent / ("component_pilot_estimator_detail." + extension)
            fig.savefig(str(target), dpi=250, bbox_inches="tight")
            print("Saved: " + str(target))
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    plot(parser.parse_args().input)

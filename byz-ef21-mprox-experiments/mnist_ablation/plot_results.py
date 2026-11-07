"""Plot paired MNIST ablation objective and test-accuracy curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


VARIANT_STYLE = {
    "full": ("Full MPROX", "#9467BD", "-"),
    "polyak": ("Polyak", "#D55E00", "--"),
    "subgradient": ("L1 subgradient", "#0072B2", "-."),
    "no_ef21": ("No EF21", "#009E73", ":"),
}
IDENTITY = ("aggregator", "attack", "variant", "seed")
PLOT_METRICS = ("train_objective", "test_accuracy")


def read_results(path):
    path = path.resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "portable_mnist_ablation_v1":
        raise ValueError("Expected a portable MNIST ablation manifest")
    protocol = manifest["protocol"]
    schedule = sorted({*range(0, protocol["rounds"] + 1, protocol["eval_every"]),
                       protocol["rounds"]})
    expected = {(a, k, v, s) for a in protocol["aggregators"] for k in protocol["attacks"]
                for v in protocol["variants"] for s in protocol["seeds"]}
    results, raw = {}, []
    for item in manifest["runs"]:
        key = tuple(item[name] for name in IDENTITY)
        if key not in expected or key in results:
            raise ValueError("Unexpected or duplicate run")
        source = (path.parent / item["metrics"]).resolve()
        if path.parent not in source.parents:
            raise ValueError("Metric path escapes experiment directory")
        with source.open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        rows = []
        for row in records:
            values = {name: float(row[name]) for name in PLOT_METRICS}
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError("Non-finite metric")
            if values["train_objective"] < 0 or not 0 <= values["test_accuracy"] <= 1:
                raise ValueError("Invalid objective or accuracy")
            values["round"] = int(row["round"])
            rows.append(values)
            raw.append(dict(zip(IDENTITY, key), **values))
        run_schedule = schedule
        if item["status"] == "diverged":
            failure = item.get("first_invalid_round")
            if type(failure) is not int or not 0 <= failure <= protocol["rounds"]:
                raise ValueError("Invalid divergence round")
            run_schedule = [step for step in schedule if step < failure]
        elif item["status"] != "completed":
            raise ValueError("Expected completed or diverged runs")
        if [row["round"] for row in rows] != run_schedule:
            raise ValueError("Recorded evaluation schedule differs")
        results[key] = rows
    if set(results) != expected:
        raise ValueError("Some experiment runs are still missing")
    return protocol, schedule, results, raw


def summarize(protocol, schedule, results):
    curves, summary = {}, []
    for a in protocol["aggregators"]:
        for k in protocol["attacks"]:
            for v in protocol["variants"]:
                seeds = [results[a, k, v, s] for s in protocol["seeds"]]
                count = min(map(len, seeds))
                x = np.asarray(schedule[:count])
                for metric in PLOT_METRICS:
                    y = np.asarray([[row[metric] for row in seed[:count]] for seed in seeds])
                    mean = y.mean(axis=0) if count else np.empty(0)
                    sd = (y.std(axis=0, ddof=1) if count and len(seeds) > 1
                          else np.zeros_like(mean))
                    curves[a, k, v, metric] = x, mean, sd
                for i, step in enumerate(x):
                    row = dict(aggregator=a, attack=k, variant=v, round=int(step),
                               n_seeds=len(seeds))
                    for metric in PLOT_METRICS:
                        _, mean, sd = curves[a, k, v, metric]
                        row[metric + "_mean"] = float(mean[i])
                        row[metric + "_sd"] = float(sd[i])
                    summary.append(row)
    return curves, summary


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(protocol, schedule, curves, out, metric):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "pdf.fonttype": 42})
    aggs, attacks = protocol["aggregators"], protocol["attacks"]
    legend_columns = min(len(protocol["variants"]), max(2, 2 * len(attacks)))
    legend_rows = (len(protocol["variants"]) + legend_columns - 1) // legend_columns
    height = 2.55 * len(aggs) + 1.1 + 0.25 * (legend_rows - 1)
    fig, axes = plt.subplots(len(aggs), len(attacks), squeeze=False,
                             figsize=(max(5.2, 3.45 * len(attacks)), height))
    fig.subplots_adjust(left=max(0.075, 0.67 / fig.get_figwidth()), right=0.98, top=0.94,
                        bottom=(1.15 + 0.25 * (legend_rows - 1)) / height,
                        wspace=0.30, hspace=0.45)
    shortened = False
    for ri, a in enumerate(aggs):
        for ci, attack in enumerate(attacks):
            ax = axes[ri, ci]
            for variant in protocol["variants"]:
                _, color, linestyle = VARIANT_STYLE[variant]
                x, mean, sd = curves[a, attack, variant, metric]
                shortened |= len(x) != len(schedule)
                if len(x):
                    low, high = mean - sd, mean + sd
                    low = np.maximum(low, 0)
                    if metric == "test_accuracy":
                        high = np.minimum(high, 1)
                    ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
                    ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=1.7)
                    if len(x) < len(schedule):
                        ax.plot(x[-1], mean[-1], "x", color=color, markersize=5)
            title = "LF-proxy" if attack == "LF" else attack
            ax.set_title("{} | {}".format(a, title))
            ax.set_xlim(0, protocol["rounds"])
            if metric == "test_accuracy":
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.25, linewidth=0.5)
            ax.set_axisbelow(True)
            if ci == 0:
                ax.set_ylabel("Test Accuracy" if metric == "test_accuracy" else "CE + L1 penalty")
            if ri == len(aggs) - 1:
                ax.set_xlabel("round")
    handles = [Line2D([], [], color=VARIANT_STYLE[v][1], linestyle=VARIANT_STYLE[v][2],
                      linewidth=1.7, label=VARIANT_STYLE[v][0]) for v in protocol["variants"]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.07),
               ncol=legend_columns, frameon=False)
    note = "{} paired seeds, mean ± sample SD.".format(len(protocol["seeds"]))
    if shortened:
        note += " × Last common valid checkpoint before divergence."
    fig.text(0.5, 0.018, note, ha="center", fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(out / (metric + "_vs_round." + extension), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a new or empty figure directory")
    protocol, schedule, results, raw = read_results(args.input)
    curves, summary = summarize(protocol, schedule, results)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "curves_by_seed.csv", raw, IDENTITY + ("round",) + PLOT_METRICS)
    fields = ("aggregator", "attack", "variant", "round", "n_seeds")
    fields += tuple(name + suffix for name in PLOT_METRICS for suffix in ("_mean", "_sd"))
    write_csv(args.out / "curves_mean_sd.csv", summary, fields)
    for metric in PLOT_METRICS:
        plot(protocol, schedule, curves, args.out, metric)
    print("Figures and raw curves saved to " + str(args.out.resolve()))


if __name__ == "__main__":
    main()

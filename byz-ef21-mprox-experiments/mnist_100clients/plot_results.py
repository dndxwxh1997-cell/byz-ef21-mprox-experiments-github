"""Plot recorded MNIST test accuracy against communication rounds."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


METHOD_COLORS = {
    "BR-CSGD": ("#0072B2", "-"),
    "BR-DIANA": ("#E69F00", "--"),
    "Byz-VR-MARINA": ("#009E73", "-."),
    "Byz-EF21-SGDM": ("#D55E00", ":"),
    "Byz-EF21-MPROX": ("#9467BD", "-"),
}
RUN_FIELDS = ("aggregator", "attack", "method", "seed")
RAW_FIELDS = RUN_FIELDS + ("round", "test_accuracy")
SUMMARY_FIELDS = RUN_FIELDS[:3] + (
    "round", "n_seeds", "test_accuracy_mean", "test_accuracy_sd",
)


def read_metrics(path, schedule):
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["round", "test_accuracy"]:
            raise ValueError("Expected round,test_accuracy columns in {}".format(path))
        for row in reader:
            try:
                step = int(row["round"])
                accuracy = float(row["test_accuracy"])
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid metric in {} line {}".format(path, reader.line_num)) from error
            if not 0 <= accuracy <= 1:
                raise ValueError("Invalid test accuracy in {} line {}".format(path, reader.line_num))
            rows.append((step, accuracy))
    if [step for step, _ in rows] != schedule:
        raise ValueError("Unexpected round schedule in {}".format(path))
    return rows


def load_results(manifest_path):
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2:
        raise ValueError("Expected the round/test-accuracy schema_version 2")
    config = manifest["config"]
    aggregators, attacks, methods, seeds = (
        config[key] for key in ("aggregators", "attacks", "methods", "seeds")
    )
    for name, values in zip(("aggregators", "attacks", "methods", "seeds"),
                            (aggregators, attacks, methods, seeds)):
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError("{} must be a nonempty list of distinct values".format(name))
    if set(methods) - set(METHOD_COLORS):
        raise ValueError("Unknown methods in experiment configuration")
    rounds = config["rounds"]
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    schedule = list(range(1, rounds + 1))
    expected = [(a, k, m, s) for a in aggregators for k in attacks for m in methods for s in seeds]
    allowed = set(expected)
    results = {}
    for run in manifest["runs"]:
        key = tuple(run[field] for field in RUN_FIELDS)
        if key not in allowed or key in results:
            raise ValueError("Unexpected or duplicate run in manifest: {}".format(key))
        path = (manifest_path.parent / run["metrics"]).resolve()
        if manifest_path.parent not in path.parents:
            raise ValueError("Metrics must be inside the experiment directory")
        status = run.get("status")
        run_schedule = schedule
        if status == "diverged":
            first_bad = run.get("first_nonfinite_round")
            if type(first_bad) is not int or not 1 <= first_bad <= rounds:
                raise ValueError("Invalid divergence round for {}".format(key))
            run_schedule = schedule[:first_bad - 1]
            if run.get("last_valid_eval_round") != first_bad - 1:
                raise ValueError("Invalid last valid round for {}".format(key))
        elif status != "completed":
            raise ValueError("Unexpected run status for {}".format(key))
        results[key] = read_metrics(path, run_schedule)
    missing = allowed - set(results)
    if missing:
        raise ValueError("Experiment has {} missing run(s)".format(len(missing)))
    return config, schedule, results


def compute_curves(config, schedule, results):
    seeds = config["seeds"]
    raw, summary, curves = [], [], {}
    for aggregator in config["aggregators"]:
        for attack in config["attacks"]:
            for method in config["methods"]:
                combo = (aggregator, attack, method)
                labels = dict(zip(RUN_FIELDS[:3], combo))
                per_seed = [results[combo + (seed,)] for seed in seeds]
                for seed, rows in zip(seeds, per_seed):
                    raw.extend(dict(labels, seed=seed, round=step, test_accuracy=accuracy)
                               for step, accuracy in rows)
                common_length = min(map(len, per_seed))
                rounds = np.asarray(schedule[:common_length], dtype=np.int64)
                mean = np.empty(0, dtype=np.float64)
                sd = np.empty(0, dtype=np.float64)
                if common_length:
                    values = np.asarray([[accuracy for _, accuracy in rows[:common_length]]
                                         for rows in per_seed], dtype=np.float64)
                    mean = values.mean(axis=0)
                    sd = (values.std(axis=0, ddof=1) if len(seeds) > 1
                          else np.zeros_like(mean))
                curves[combo] = (rounds, mean, sd)
                summary.extend(dict(labels, round=int(step), n_seeds=len(seeds),
                                    test_accuracy_mean=float(value), test_accuracy_sd=float(spread))
                               for step, value, spread in zip(rounds, mean, sd))
    return raw, summary, curves


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(config, curves, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    aggregators, attacks, methods = (config[key] for key in ("aggregators", "attacks", "methods"))
    nrows, ncols = len(aggregators), len(attacks)
    truncated = any(len(x) < config["rounds"] for x, _, _ in curves.values())
    empty = any(not len(x) for x, _, _ in curves.values())
    legend_cols = min(len(methods), max(1, 2 * ncols))
    legend_rows = (len(methods) + legend_cols - 1) // legend_cols
    footer_space = 0.14 * (int(truncated) + int(empty))
    height = 2.55 * nrows + 1.0 + 0.25 * (legend_rows - 1) + footer_space
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(max(5.2, 3.45 * ncols), height), sharey=True)
    fig.subplots_adjust(left=max(0.066, 0.67 / fig.get_figwidth()), right=0.975,
                        top=1 - 0.25 / height,
                        bottom=(0.94 + 0.25 * legend_rows + footer_space) / height,
                        wspace=0.28, hspace=0.52)
    handles = []
    for method in methods:
        color, linestyle = METHOD_COLORS[method]
        handles.append(Line2D([], [], color=color, linestyle=linestyle,
                              linewidth=1.7, label=method))
    for ri, aggregator in enumerate(aggregators):
        for ci, attack in enumerate(attacks):
            ax = axes[ri, ci]
            for method in methods:
                x, mean, sd = curves[aggregator, attack, method]
                if not len(x):
                    continue
                color, linestyle = METHOD_COLORS[method]
                ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                                color=color, alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=1.7)
                if len(x) < config["rounds"]:
                    ax.plot(x[-1], mean[-1], marker="x", color=color, markersize=5)
            ax.set_title("{} | {}".format(aggregator, attack), fontsize=13)
            ax.set_xlim(0, config["rounds"])
            ax.set_ylim(0, 1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(True, alpha=0.25, linewidth=0.5)
            ax.set_axisbelow(True)
            if ci == 0:
                ax.set_ylabel("Test Accuracy")
            if ri == nrows - 1:
                ax.set_xlabel("round")
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight("bold")
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, (0.30 + footer_space) / height),
               ncol=legend_cols, frameon=False, prop={"weight": "bold", "size": 10})
    note = ("{} paired seeds, mean ± one sample SD.".format(len(config["seeds"]))
            if len(config["seeds"]) > 1 else "One seed, recorded test accuracy.")
    if truncated:
        note += "\n× Last shared valid round before a run diverged."
    if empty:
        note += "\nMethods with no shared valid rounds have no curve."
    fig.text(0.5, 0.04 / height, note, va="bottom", ha="center", fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(output / ("test_accuracy_vs_round." + extension), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Experiment manifest.json")
    parser.add_argument("--out", type=Path, required=True, help="New or empty figure directory")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    config, schedule, results = load_results(args.input)
    raw, summary, curves = compute_curves(config, schedule, results)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "curves_by_seed.csv", RAW_FIELDS, raw)
    write_csv(args.out / "curves_mean_sd.csv", SUMMARY_FIELDS, summary)
    plot(config, curves, args.out)
    print("Exported {} raw accuracy points and {} summary points to {}".format(
        len(raw), len(summary), args.out.resolve()))


if __name__ == "__main__":
    main()

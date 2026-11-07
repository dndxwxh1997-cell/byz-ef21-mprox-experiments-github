"""Export training accuracy against cumulative uplink bits from recorded runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


METHOD_COLORS = {
    "BR-CSGD": ("#0072B2", "-"),
    "BR-DIANA": ("#E69F00", "--"),
    "Byz-VR-MARINA": ("#009E73", "-."),
    "Byz-EF21-SGDM": ("#D55E00", ":"),
    "Byz-EF21-MPROX": ("#9467BD", "-"),
}
RUN_FIELDS = ("aggregator", "attack", "method", "seed")
RAW_FIELDS = RUN_FIELDS + (
    "round", "cumulative_upload_bits_total", "cumulative_upload_bits_per_client",
    "train_accuracy",
)
SUMMARY_FIELDS = RUN_FIELDS[:3] + (
    "round", "n_seeds", "cumulative_upload_bits_per_client_mean",
    "train_accuracy_mean", "train_accuracy_sd",
)


def expected_rounds(rounds, eval_every):
    if not all(type(value) is int and value > 0 for value in (rounds, eval_every)):
        raise ValueError("rounds and eval_every must be positive integers")
    schedule = list(range(0, rounds, eval_every))
    return schedule + [rounds]


def read_metrics(path, schedule):
    rows = []
    required = {"round", "train_accuracy", "cumulative_upload_bits_total"}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing required metric columns in {}".format(path))
        for row in reader:
            try:
                step = int(row["round"])
                bits = int(row["cumulative_upload_bits_total"])
                accuracy = float(row["train_accuracy"])
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid metric in {} line {}".format(path, reader.line_num)) from error
            if not 0 <= accuracy <= 1 or bits < 0:
                raise ValueError("Invalid accuracy or bit count in {} line {}".format(path, reader.line_num))
            if bits < (rows[-1][1] if rows else 0):
                raise ValueError("Cumulative communication decreases in {}".format(path))
            rows.append((step, bits, accuracy))
    if [step for step, _, _ in rows] != schedule:
        raise ValueError("Unexpected evaluation round schedule in {}".format(path))
    if rows[0][1] != 0:
        raise ValueError("Round 0 should have zero cumulative training uplink bits in {}".format(path))
    return rows


def load_results(manifest_path):
    manifest_path = manifest_path.resolve()
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    config = manifest["config"]
    aggregators, attacks, methods, seeds = (
        config[key] for key in ("aggregators", "attacks", "methods", "seeds")
    )
    for name, values in zip(("aggregators", "attacks", "methods", "seeds"),
                            (aggregators, attacks, methods, seeds)):
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError("{} must be a non-empty list of distinct values".format(name))
    if set(methods) - set(METHOD_COLORS):
        raise ValueError("Unknown methods: {}".format(set(methods) - set(METHOD_COLORS)))
    clients = config["clients"]
    if type(clients) is not int or clients <= 0:
        raise ValueError("clients must be a positive integer")
    schedule = expected_rounds(config["rounds"], config["eval_every"])

    expected_runs = [
        (aggregator, attack, method, seed)
        for aggregator in aggregators for attack in attacks
        for method in methods for seed in seeds
    ]
    allowed = set(expected_runs)
    found = {}
    for run in manifest["runs"]:
        key = tuple(run[field] for field in RUN_FIELDS)
        if key not in allowed:
            raise ValueError("Unconfigured run in manifest: {}".format(key))
        if key in found:
            raise ValueError("Duplicate run in manifest: {}".format(key))
        metrics_path = (manifest_path.parent / run["metrics"]).resolve()
        if manifest_path.parent not in metrics_path.parents:
            raise ValueError("Metrics path must be inside the experiment directory: {}".format(metrics_path))
        status = run.get("status", "completed")
        run_schedule = schedule
        if status == "diverged":
            first_bad = run.get("first_nonfinite_round")
            if type(first_bad) is not int or not 1 <= first_bad <= config["rounds"]:
                raise ValueError("Invalid divergence round for {}".format(key))
            run_schedule = [step for step in schedule if step < first_bad]
            if run.get("last_valid_eval_round") != run_schedule[-1]:
                raise ValueError("Invalid last valid evaluation round for {}".format(key))
        elif status != "completed":
            raise ValueError("Invalid run status for {}".format(key))
        found[key] = metrics_path, run_schedule
    missing = [key for key in expected_runs if key not in found]
    if missing:
        raise ValueError("Experiment has {} missing run(s), first missing: {}".format(len(missing), missing[0]))

    results = {key: read_metrics(*found[key]) for key in expected_runs}
    return config, schedule, results


def compute_curves(config, schedule, results):
    clients = config["clients"]
    seeds = config["seeds"]
    raw, summary, curves = [], [], {}
    for aggregator in config["aggregators"]:
        for attack in config["attacks"]:
            for method in config["methods"]:
                combo = (aggregator, attack, method)
                labels = dict(zip(RUN_FIELDS[:3], combo))
                per_seed = [results[combo + (seed,)] for seed in seeds]
                for seed, rows in zip(seeds, per_seed):
                    raw.extend(dict(labels, seed=seed, round=step, train_accuracy=accuracy,
                                    cumulative_upload_bits_total=bits,
                                    cumulative_upload_bits_per_client=bits / clients)
                               for step, bits, accuracy in rows)
                # Keep all configured seeds at every plotted point. Each run's
                # longer valid prefix is still available in the raw export.
                common_length = min(map(len, per_seed))
                common = [rows[:common_length] for rows in per_seed]
                bits = np.asarray([[bits for _, bits, _ in rows] for rows in common],
                                  dtype=np.float64)
                accuracy = np.asarray([[score for _, _, score in rows] for rows in common],
                                      dtype=np.float64)
                mean_bits = bits.mean(axis=0) / clients
                mean_acc = accuracy.mean(axis=0)
                sd_acc = (accuracy.std(axis=0, ddof=1) if len(seeds) > 1
                          else np.zeros_like(mean_acc))
                curves[combo] = (mean_bits, mean_acc, sd_acc)
                summary.extend(dict(labels, round=step, n_seeds=len(seeds),
                                    cumulative_upload_bits_per_client_mean=x,
                                    train_accuracy_mean=y, train_accuracy_sd=sd)
                               for step, x, y, sd in zip(schedule, mean_bits, mean_acc, sd_acc))
    return raw, summary, curves


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(config, curves, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    aggregators, attacks, methods = (config[key] for key in ("aggregators", "attacks", "methods"))
    nrows, ncols = len(aggregators), len(attacks)
    full_length = len(expected_rounds(config["rounds"], config["eval_every"]))
    has_truncated_curve = any(len(x) < full_length for x, _, _ in curves.values())
    footer_space = 0.14 if has_truncated_curve else 0
    legend_cols = min(len(methods), max(1, 2 * ncols))
    legend_rows = (len(methods) + legend_cols - 1) // legend_cols
    height = 2.55 * nrows + 1.0 + 0.25 * (legend_rows - 1) + footer_space
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(max(5.2, 3.45 * ncols), height), sharey=True)
    fig.subplots_adjust(left=max(0.066, 0.67 / fig.get_figwidth()), right=0.975,
                        top=1 - 0.25 / height, bottom=(0.94 + 0.25 * legend_rows + footer_space) / height,
                        wspace=0.28, hspace=0.52)
    handles = []
    for ri, aggregator in enumerate(aggregators):
        for ci, attack in enumerate(attacks):
            ax = axes[ri, ci]
            for method in methods:
                x, y, sd = curves[aggregator, attack, method]
                color, linestyle = METHOD_COLORS[method]
                ax.fill_between(x, np.clip(y - sd, 0, 1), np.clip(y + sd, 0, 1),
                                color=color, alpha=0.15, linewidth=0)
                line, = ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.7,
                                label=method)
                if len(x) < full_length:
                    ax.plot(x[-1], y[-1], marker="x", color=color, markersize=5,
                            clip_on=False)
                if ri == ci == 0:
                    handles.append(line)
            ax.set_title("{} | {}".format(aggregator, attack), fontsize=13)
            ax.set_ylim(0, 1)
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))
            ax.xaxis.set_major_formatter(formatter)
            ax.grid(True, alpha=0.25, linewidth=0.5)
            ax.set_axisbelow(True)
            if ci == 0:
                ax.set_ylabel("Training Accuracy")
            if ri == nrows - 1:
                ax.set_xlabel("Uplink bits/client", fontsize=10)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight("bold")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, (0.30 + footer_space) / height),
               ncol=legend_cols, frameon=False, prop={"weight": "bold", "size": 10})
    nseeds = len(config["seeds"])
    note = ("{} seeds, mean ± one sample SD at matching rounds.".format(nseeds)
            if nseeds > 1 else "One seed, values shown at measured rounds.")
    note = "Uplink bits are cumulative. " + note
    if has_truncated_curve:
        note += "\n× Last evaluation shared by all seeds before a run diverged."
    fig.text(0.5, 0.04 / height, note, va="bottom", ha="center", fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(output / ("train_accuracy_vs_communication." + extension),
                    dpi=300, facecolor="white")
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
    print("Exported {} raw points and {} summary points to {}".format(
        len(raw), len(summary), args.out.resolve()))


if __name__ == "__main__":
    main()

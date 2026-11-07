"""Plot saved momentum-ablation means with one-SEM uncertainty bands.

This utility reads result JSON only; it has no torch or dataset dependency.
"""

import argparse
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


METHOD_STYLES = {
    "STORM (full)": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.0},
    "Heavy-ball": {"color": "#D55E00", "linestyle": "--", "linewidth": 1.8},
    "No momentum": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8},
}
AGGREGATORS = {"RFA": "RFA", "CWMed": "Coordinate median", "CWTM": "Trimmed mean"}
ATTACKS = {"SF": "SF", "IPM": "IPM", "LF": "LF", "ALIE": "ALIE"}
METRIC_LABELS = {
    "test_acc": "Test accuracy",
    "test_loss": "Test loss",
    "train_loss": "Training loss",
}


def _names(container, key, supported):
    values = container.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty '{}' list in the result metadata.".format(key))
    if any(not isinstance(value, str) for value in values):
        raise ValueError("All '{}' entries must be strings.".format(key))
    if len(set(values)) != len(values):
        raise ValueError("Duplicate entries in '{}' are not supported.".format(key))
    unknown = [value for value in values if value not in supported]
    if unknown:
        raise ValueError("Unknown {}: {}. Supported values: {}.".format(
            key, ", ".join(unknown), ", ".join(supported)))
    return values


def _array(values, label):
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("{} must be a numeric array.".format(label)) from error
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a nonempty, finite, one-dimensional array.".format(label))
    return result


def _series(record, metric, label):
    mean = _array(record[metric], label + "/" + metric)
    sem_key = metric + "_sem"
    if sem_key in record:
        sem = _array(record[sem_key], label + "/" + sem_key)
    elif metric + "_std" in record:
        n_runs = record.get("n_runs")
        if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 1:
            raise ValueError("{} needs a positive integer n_runs to convert std to SEM.".format(label))
        sem = _array(record[metric + "_std"], label + "/" + metric + "_std") / np.sqrt(n_runs)
    else:
        raise ValueError("{} is missing {}; save SEM (or std and n_runs) before plotting.".format(
            label, sem_key))
    if sem.shape != mean.shape or np.any(sem < 0):
        raise ValueError("{} SEM must be nonnegative and match the mean array length.".format(label))
    return mean, sem


def plot_results(json_path, out_dir=None, metrics=("test_acc", "test_loss")):
    """Save attack-row/aggregator-column PNG and PDF figures; return their paths."""
    json_path = Path(json_path).resolve()
    with json_path.open("r", encoding="utf-8") as source:
        results = json.load(source)
    if not isinstance(results, dict) or not isinstance(results.get("config"), dict):
        raise ValueError("Result JSON must contain a config object.")
    config = results["config"]
    aggregators = _names(config, "aggregators", AGGREGATORS)
    attacks = _names(config, "attacks", ATTACKS)
    methods = _names(results, "methods", METHOD_STYLES)
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Result config must contain the nonempty seeds list used in the runs.")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("All config/seeds entries must be integers.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("The config/seeds list contains duplicate seeds.")
    averaged = results.get("averaged")
    if not isinstance(averaged, dict) or not averaged:
        raise ValueError("No averaged results are available to plot; run the experiment first.")
    if isinstance(metrics, str):
        metrics = (metrics,)
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics):
        raise ValueError("Specify one or more distinct metrics to plot.")
    unknown_metrics = [metric for metric in metrics if metric not in METRIC_LABELS]
    if unknown_metrics:
        raise ValueError("Unknown metrics: {}. Supported metrics: {}.".format(
            ", ".join(map(str, unknown_metrics)), ", ".join(METRIC_LABELS)))

    # Validate all requested data before writing any figure.
    curves = {}
    missing = 0
    incomplete = {}
    for metric in metrics:
        count = 0
        for attack in attacks:
            for aggregator in aggregators:
                combo_key = aggregator + "|" + attack
                combo = averaged.get(combo_key, {})
                if not isinstance(combo, dict):
                    raise ValueError("averaged/{} must be an object.".format(combo_key))
                for method in methods:
                    record = combo.get(method, {})
                    if not isinstance(record, dict):
                        raise ValueError("averaged/{}/{} must be an object.".format(combo_key, method))
                    if metric not in record or record[metric] == []:
                        missing += 1
                        continue
                    label = "averaged/{}/{}".format(combo_key, method)
                    n_runs = record.get("n_runs")
                    if (isinstance(n_runs, bool) or not isinstance(n_runs, int)
                            or not 1 <= n_runs <= len(seeds)):
                        raise ValueError("{} needs integer n_runs between 1 and the {} configured seeds.".format(
                            label, len(seeds)))
                    if n_runs < len(seeds):
                        incomplete[combo_key + "/" + method] = n_runs
                    curves[(metric, attack, aggregator, method)] = _series(record, metric, label)
                    count += 1
        if not count:
            raise ValueError("No {} data match the configured methods, aggregators, and attacks.".format(metric))
    if missing:
        warnings.warn("{} requested curves are missing; missing panels are marked 'No data'.".format(missing))
    if incomplete:
        details = ["{}: {}/{}".format(label, count, len(seeds))
                   for label, count in list(incomplete.items())[:6]]
        if len(incomplete) > 6:
            details.append("and {} more curves".format(len(incomplete) - 6))
        warnings.warn("Some curves have incomplete run counts ({}). Means and SEM use available runs.".format(
            "; ".join(details)))

    destination = Path(out_dir).resolve() if out_dir is not None else json_path.parent
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for metric in metrics:
        height = 2.8 * len(attacks) + 1.3
        fig, axes = plt.subplots(len(attacks), len(aggregators), squeeze=False,
                                 figsize=(4.2 * len(aggregators), height))
        try:
            legend_handles = {}
            for row, attack in enumerate(attacks):
                for col, aggregator in enumerate(aggregators):
                    ax = axes[row, col]
                    panel_has_data = False
                    for method in methods:
                        curve = curves.get((metric, attack, aggregator, method))
                        if curve is None:
                            continue
                        mean, sem = curve
                        rounds = np.arange(1, mean.size + 1)
                        style = METHOD_STYLES[method]
                        line, = ax.plot(rounds, mean, label=method, **style)
                        ax.fill_between(rounds, mean - sem, mean + sem,
                                        color=style["color"], alpha=0.16, linewidth=0)
                        legend_handles[method] = line
                        panel_has_data = True
                    if row == 0:
                        ax.set_title(AGGREGATORS[aggregator], fontsize=12)
                    if col == 0:
                        ax.set_ylabel(ATTACKS[attack] + "\n" + METRIC_LABELS[metric], fontsize=11)
                    if row == len(attacks) - 1:
                        ax.set_xlabel("Communication round", fontsize=10)
                    ax.grid(alpha=0.25, linewidth=0.5)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                    ax.tick_params(labelsize=9)
                    if panel_has_data:
                        left, right = ax.get_xlim()
                        ax.set_xlim(left=max(1, left), right=max(right, 2))
                    else:
                        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                                transform=ax.transAxes, color="gray")

            fig.suptitle("Momentum ablation: " + METRIC_LABELS[metric], fontsize=14, y=0.995)
            handles = [legend_handles[method] for method in methods if method in legend_handles]
            fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                       bbox_to_anchor=(0.5, 0.45 / height), fontsize=10)
            if incomplete:
                caption = ("Some curves incomplete; means and SEM use available runs.\n"
                           "Configured seeds: " + ", ".join(map(str, seeds)))
                caption += ". Shading: +/-1 SEM."
            else:
                caption = "Lines: mean across runs; shading: +/-1 SEM.\nSeeds: " + ", ".join(map(str, seeds))
            fig.text(0.5, 0.06 / height, caption, ha="center", va="bottom", fontsize=8)
            fig.tight_layout(rect=(0, 1.0 / height, 1, 1 - 0.6 / height), h_pad=1.5)
            for extension in ("png", "pdf"):
                path = destination / ("momentum_ablation_" + metric + "." + extension)
                fig.savefig(str(path), dpi=250, bbox_inches="tight")
                paths.append(str(path))
        finally:
            plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Plot saved momentum-ablation means with +/-1 SEM bands.")
    parser.add_argument("--input", required=True, help="Momentum-ablation result JSON.")
    parser.add_argument("--out", default=None, help="Output directory (default: input JSON directory).")
    parser.add_argument("--all_metrics", action="store_true", help="Also plot training loss.")
    args = parser.parse_args()
    metrics = ("test_acc", "test_loss", "train_loss") if args.all_metrics else ("test_acc", "test_loss")
    try:
        paths = plot_results(args.input, out_dir=args.out, metrics=metrics)
    except (OSError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)


if __name__ == "__main__":
    main()

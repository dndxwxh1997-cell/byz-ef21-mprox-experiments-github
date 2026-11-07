"""Plot complete raw component-ablation runs as mean +/- sample SD.

No training code, torch import, synthetic data, or cached averages are used.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


VARIANT_STYLES = {
    "full": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.1},
    "polyak": {"color": "#D55E00", "linestyle": "--", "linewidth": 1.8},
    "subgradient": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8},
    "random_contractive": {"color": "#CC79A7", "linestyle": ":", "linewidth": 2.0},
}
METRICS = (
    ("train_objective", "Training objective (cross-entropy + L1)"),
    ("test_accuracy", "Test accuracy"),
)


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError("{} must be a finite number.".format(label))
    return float(value)


def _completed_statistics(results):
    """Validate paired runs and compute sample statistics from their raw metrics."""
    if not isinstance(results, dict) or not isinstance(results.get("config"), dict):
        raise ValueError("Result JSON must contain a config object.")
    config = results["config"]
    expected = {"dataset": "mnist", "model": "linear", "aggregator": "CWTM", "attack": "IPM"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("This figure expects config/{}={!r}; received {!r}.".format(
                key, value, config.get(key)))
    epochs = config.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("config/epochs must be a positive integer.")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise ValueError("At least two configured seeds are required for sample SD (ddof=1).")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("config/seeds must contain integer seeds.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("config/seeds must not contain duplicate seeds.")
    smoke = config.get("smoke", False)
    if not isinstance(smoke, bool):
        raise ValueError("config/smoke must be a Boolean when provided.")

    variants = results.get("variants")
    if not isinstance(variants, dict) or set(variants) != set(VARIANT_STYLES):
        raise ValueError("variants must contain exactly: {}.".format(
            ", ".join(VARIANT_STYLES)))
    if any(not isinstance(label, str) or not label.strip() for label in variants.values()):
        raise ValueError("Every variant must have a nonempty display label.")
    if len(set(variants.values())) != len(variants):
        raise ValueError("Variant display labels must be distinct.")
    runs = results.get("runs")
    if not isinstance(runs, dict):
        raise ValueError("No raw runs object is available; run the component ablation first.")

    rounds = list(range(epochs + 1))
    arrays = {variant: {metric: [] for metric, _ in METRICS} for variant in VARIANT_STYLES}
    for seed in seeds:
        paired = runs.get(str(seed))
        if not isinstance(paired, dict):
            raise ValueError("Missing runs for configured seed {}; incomplete results cannot be plotted.".format(seed))
        for variant in VARIANT_STYLES:
            run = paired.get(variant)
            label = "runs/{}/{}".format(seed, variant)
            if not isinstance(run, dict) or run.get("status") != "complete":
                raise ValueError("{} is not complete; all configured paired runs are required.".format(label))
            records = run.get("metrics")
            if not isinstance(records, list) or len(records) != epochs + 1:
                raise ValueError("{} must contain all {} metric records (rounds 0..{}).".format(
                    label, epochs + 1, epochs))
            values = {metric: [] for metric, _ in METRICS}
            for expected_round, record in zip(rounds, records):
                if (not isinstance(record, dict) or isinstance(record.get("round"), bool)
                        or not isinstance(record.get("round"), int)
                        or record["round"] != expected_round):
                    raise ValueError("{} metric rounds must be ordered exactly 0..{}.".format(label, epochs))
                prefix = label + "/round=" + str(expected_round)
                for metric, _ in METRICS:
                    values[metric].append(_number(record.get(metric), prefix + "/" + metric))
                # Confirm the reported objective includes the logged L1 term.
                train_ce = _number(record.get("train_ce"), prefix + "/train_ce")
                l1_penalty = _number(record.get("l1_penalty"), prefix + "/l1_penalty")
                if l1_penalty < 0 or not np.isclose(values["train_objective"][-1], train_ce + l1_penalty,
                                                   rtol=1e-6, atol=1e-9):
                    raise ValueError("{} train_objective must equal train_ce + nonnegative l1_penalty.".format(prefix))
                if not 0 <= values["test_accuracy"][-1] <= 1:
                    raise ValueError("{} test_accuracy must be a fraction between 0 and 1.".format(prefix))
            for metric, _ in METRICS:
                arrays[variant][metric].append(values[metric])

    statistics = {}
    for variant in VARIANT_STYLES:
        statistics[variant] = {}
        for metric, _ in METRICS:
            matrix = np.asarray(arrays[variant][metric], dtype=float)
            statistics[variant][metric] = (matrix.mean(axis=0), matrix.std(axis=0, ddof=1))
    return config, variants, np.asarray(rounds), statistics


def plot_results(json_path, out_dir=None):
    """Save a 1x2 PDF/PNG figure from all completed runs; return absolute paths."""
    source_path = Path(json_path).resolve()
    with source_path.open("r", encoding="utf-8") as source:
        results = json.load(source)
    config, labels, rounds, statistics = _completed_statistics(results)
    destination = Path(out_dir).resolve() if out_dir is not None else source_path.parent
    destination.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    try:
        handles = []
        for panel, (metric, metric_label) in enumerate(METRICS):
            ax = axes[panel]
            for variant, style in VARIANT_STYLES.items():
                mean, std = statistics[variant][metric]
                line, = ax.plot(rounds, mean, label=labels[variant], **style)
                ax.fill_between(rounds, mean - std, mean + std,
                                color=style["color"], alpha=0.15, linewidth=0)
                if panel == 0:
                    handles.append(line)
            ax.set_xlabel("Communication round", fontsize=10)
            ax.set_ylabel(metric_label, fontsize=10)
            ax.set_xlim(0, config["epochs"])
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.tick_params(labelsize=9)
            ax.grid(alpha=0.25, linewidth=0.5)
            ax.set_title("(a) Training objective" if panel == 0 else "(b) Test accuracy", fontsize=11)
        title = "MNIST linear model: CWTM aggregation, IPM attack"
        if config.get("smoke", False):
            title = "SMOKE TEST (functional check): " + title
        fig.suptitle(title, fontsize=12, y=0.99)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075),
                   ncol=4, frameon=False, fontsize=9)
        caption = ("Lines: mean across {} paired seeds; shading: +/-1 sample SD (ddof=1). "
                   "Round 0 is initialization.\nSeeds: {}.").format(
                       len(config["seeds"]), ", ".join(map(str, config["seeds"])))
        fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, 0.21, 1, 0.93), w_pad=2.0)
        paths = []
        for extension in ("pdf", "png"):
            path = destination / ("component_ablation." + extension)
            fig.savefig(str(path), dpi=300, bbox_inches="tight")
            paths.append(str(path))
        return paths
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot complete component-ablation runs with sample-SD bands.")
    parser.add_argument("--input", required=True, help="Raw component-ablation result JSON.")
    parser.add_argument("--out", default=None, help="Output directory (default: input JSON directory).")
    args = parser.parse_args()
    try:
        paths = plot_results(args.input, out_dir=args.out)
    except (OSError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)


if __name__ == "__main__":
    main()

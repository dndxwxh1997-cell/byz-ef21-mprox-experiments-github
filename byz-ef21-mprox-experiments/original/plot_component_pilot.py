"""Offline plots of complete final runs after the shared-parameter pilot.

Only NumPy and Matplotlib are imported. Run this script in a separate
process after training so plotting never imports torch or its OpenMP runtime.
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


STYLES = {
    "full": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.1},
    "polyak": {"color": "#D55E00", "linestyle": "--", "linewidth": 1.8},
    "subgradient": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8},
    "random_contractive": {"color": "#CC79A7", "linestyle": ":", "linewidth": 2.0},
}
ROUND_FIELDS = (
    "train_objective", "test_accuracy", "exact_zero_fraction", "near_zero_fraction",
    "update_seconds", "diagnostic_seconds", "evaluation_seconds", "elapsed_seconds",
)
DIAGNOSTIC_FIELDS = ("estimator_mse", "tracking_mse", "prox_gradient_mapping_sq")


def _number(value, label, nonnegative=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError("{} must be a finite numeric value, not null.".format(label))
    if nonnegative and value < 0:
        raise ValueError("{} must be nonnegative.".format(label))
    return float(value)


def _round_list(value, label, final_round):
    if (not isinstance(value, list) or not value
            or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
            or value != sorted(set(value)) or value[0] != 0 or value[-1] != final_round):
        raise ValueError("{} must be strictly increasing integer rounds including 0 and {}.".format(
            label, final_round))
    return value


def _records(run, field, expected_rounds, label):
    records = run.get(field)
    if not isinstance(records, list) or len(records) != len(expected_rounds):
        raise ValueError("{}/{} is incomplete; expected {} records.".format(
            label, field, len(expected_rounds)))
    for record, round_id in zip(records, expected_rounds):
        if (not isinstance(record, dict) or isinstance(record.get("round"), bool)
                or not isinstance(record.get("round"), int) or record["round"] != round_id):
            raise ValueError("{}/{} must follow the configured rounds exactly.".format(label, field))
    return records


def _moments(matrix):
    """Mean/sample SD without replacing undefined compression ratios by zero."""
    values = np.asarray(matrix, dtype=float)
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    mean = np.full(values.shape[1], np.nan)
    np.divide(np.where(finite, values, 0.0).sum(axis=0), counts,
              out=mean, where=counts > 0)
    centered = np.where(finite, values - mean, 0.0)
    variance = np.full(values.shape[1], np.nan)
    np.divide((centered ** 2).sum(axis=0), counts - 1,
              out=variance, where=counts > 1)
    return mean, np.sqrt(variance), counts


def _completed_statistics(data):
    if not isinstance(data, dict) or not isinstance(data.get("protocol"), dict):
        raise ValueError("Result JSON must contain a protocol object.")
    protocol = data["protocol"]
    seeds = protocol.get("final_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 5
            or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
            or len(set(seeds)) != 5):
        raise ValueError("protocol/final_seeds must contain five distinct integer seeds.")
    final_round = protocol.get("final_rounds")
    if isinstance(final_round, bool) or not isinstance(final_round, int) or final_round < 1:
        raise ValueError("protocol/final_rounds must be a positive integer.")
    if not isinstance(protocol.get("smoke", False), bool):
        raise ValueError("protocol/smoke must be a Boolean.")
    diagnostic_rounds = _round_list(protocol.get("final_diagnostic_rounds"),
                                    "protocol/final_diagnostic_rounds", final_round)
    rounds = list(range(final_round + 1))
    variants = data.get("variants")
    if not isinstance(variants, dict) or set(variants) != set(STYLES):
        raise ValueError("variants must contain exactly: {}.".format(
            ", ".join(STYLES)))
    if any(not isinstance(label, str) or not label.strip() for label in variants.values()):
        raise ValueError("Every variant needs a nonempty display label.")
    if len(set(variants.values())) != len(STYLES):
        raise ValueError("Variant display labels must be distinct.")
    runs = data.get("final_runs")
    if not isinstance(runs, dict):
        raise ValueError("No final_runs object is available; finish final training before plotting.")

    fields = ROUND_FIELDS + DIAGNOSTIC_FIELDS + ("compression_relative_error",)
    arrays = {field: {variant: [] for variant in STYLES} for field in fields}
    undefined_ratios = 0
    for seed in seeds:
        paired = runs.get(str(seed))
        if not isinstance(paired, dict):
            raise ValueError("Missing final runs for configured seed {}.".format(seed))
        for variant in STYLES:
            run = paired.get(variant)
            label = "final_runs/{}/{}".format(seed, variant)
            if not isinstance(run, dict) or run.get("status") != "complete":
                raise ValueError("{} is not complete; all five seeds and four variants are required.".format(label))
            history = _records(run, "metrics", rounds, label)
            diagnostics = _records(run, "grad_diagnostics", diagnostic_rounds, label)
            series = {field: [] for field in fields}
            for record in history:
                round_id = record["round"]
                prefix = label + "/round=" + str(round_id)
                for field in ROUND_FIELDS:
                    series[field].append(_number(record.get(field), prefix + "/" + field))
                for field in ("test_accuracy", "exact_zero_fraction", "near_zero_fraction"):
                    if series[field][-1] > 1:
                        raise ValueError("{}/{} must be a fraction in [0, 1].".format(prefix, field))
                if series["near_zero_fraction"][-1] + 1e-12 < series["exact_zero_fraction"][-1]:
                    raise ValueError("{}/near_zero_fraction cannot be smaller than exact_zero_fraction.".format(prefix))

                denominator = record.get("compression_delta_sq_sum")
                numerator = record.get("compression_error_sq_sum")
                ratio = record.get("compression_relative_error")
                if round_id == 0:
                    if any(value is not None for value in (denominator, numerator, ratio)):
                        raise ValueError("{} compression quantities must be null before the first update.".format(prefix))
                    series["compression_relative_error"].append(np.nan)
                else:
                    denominator = _number(denominator, prefix + "/compression_delta_sq_sum")
                    numerator = _number(numerator, prefix + "/compression_error_sq_sum")
                    if denominator == 0:
                        if numerator != 0 or ratio is not None:
                            raise ValueError("{} zero compression energy requires zero error energy and a null ratio.".format(prefix))
                        series["compression_relative_error"].append(np.nan)
                        undefined_ratios += 1
                    else:
                        ratio = _number(ratio, prefix + "/compression_relative_error")
                        if not np.isclose(ratio, numerator / denominator, rtol=1e-6, atol=1e-12):
                            raise ValueError("{} compression ratio must equal pooled error/delta energy.".format(prefix))
                        series["compression_relative_error"].append(ratio)
            for record in diagnostics:
                prefix = label + "/diagnostic_round=" + str(record["round"])
                for field in DIAGNOSTIC_FIELDS:
                    series[field].append(_number(record.get(field), prefix + "/" + field))
            for field in fields:
                arrays[field][variant].append(series[field])

    statistics = {field: {variant: _moments(arrays[field][variant]) for variant in STYLES}
                  for field in fields}
    if undefined_ratios:
        warnings.warn("{} post-initialization compression ratios have zero denominator and are omitted. "
                      "Their panel uses available seeds per round; sample SD requires at least two.".format(
                          undefined_ratios))
    return protocol, variants, np.asarray(rounds), np.asarray(diagnostic_rounds), statistics


def _draw_panel(ax, field, x, statistics, labels, ylabel, sparse=False):
    handles = []
    for variant, style in STYLES.items():
        mean, std, _ = statistics[field][variant]
        options = dict(style)
        if sparse:
            options.update(marker="o", markersize=3.0)
        line, = ax.plot(x, mean, label=labels[variant], **options)
        ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.15, linewidth=0)
        handles.append(line)
    ax.set_xlabel("Communication round", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlim(0, x[-1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.5)
    return handles


def plot_results(path, out_dir=None):
    """Save performance and mechanism PDF/PNG figures from complete final runs."""
    source_path = Path(path).resolve()
    with source_path.open("r", encoding="utf-8") as source:
        data = json.load(source)
    protocol, labels, rounds, diagnostic_rounds, statistics = _completed_statistics(data)
    destination = Path(out_dir).resolve() if out_dir is not None else source_path.parent
    destination.mkdir(parents=True, exist_ok=True)
    smoke = "SMOKE TEST (functional check): " if protocol.get("smoke", False) else ""
    seed_caption = "Five paired seeds: {}. Mean +/-1 sample SD (ddof=1).".format(
        ", ".join(map(str, protocol["final_seeds"])))
    specifications = (
        ("component_pilot_performance", 1, 2, (10.8, 4.2), (
            ("train_objective", "(a) Honest-client training objective", "Cross-entropy + L1 penalty", False),
            ("test_accuracy", "(b) Test accuracy", "Test accuracy (fraction)", False),
        )),
        ("component_pilot_mechanisms", 2, 2, (10.8, 7.0), (
            ("exact_zero_fraction", "(a) Exact parameter zeros", "Exact-zero fraction (weights and bias)", False),
            ("estimator_mse", "(b) Gradient-estimator error", "Estimator MSE (gradient excludes L1)", True),
            ("compression_relative_error", "(c) Compression error", "Within-round pooled energy ratio", False),
            ("tracking_mse", "(d) EF21 tracking error", "Tracking MSE (g - v, per coordinate)", True),
        )),
    )
    paths = []
    for filename, rows, cols, figsize, panels in specifications:
        fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
        try:
            handles = None
            for ax, (field, title, ylabel, sparse) in zip(axes.flat, panels):
                current = _draw_panel(ax, field, diagnostic_rounds if sparse else rounds,
                                      statistics, labels, ylabel, sparse=sparse)
                if handles is None:
                    handles = current
                ax.set_title(title, fontsize=11)
            fig.suptitle(smoke + "Shared-parameter component ablation", fontsize=12, y=0.99)
            if rows == 1:
                caption = seed_caption + "\nObjective and exact zeros include bias; round 0 is initialization."
                bottom = 0.21
            else:
                counts = np.concatenate([statistics["compression_relative_error"][variant][2][1:]
                                         for variant in STYLES])
                count_label = "{}".format(int(counts[0])) if np.all(counts == counts[0]) else "{}--{}".format(
                    int(counts.min()), int(counts.max()))
                caption = (seed_caption + "\nGradient diagnostics exclude L1; zeros and the L1 penalty include bias. "
                           "Compression: {} valid seeds/round; zero-energy ratios omitted.").format(count_label)
                bottom = 0.135
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, bottom * 0.35),
                       ncol=4, frameon=False, fontsize=9)
            fig.text(0.5, 0.008, caption, ha="center", va="bottom", fontsize=8)
            fig.tight_layout(rect=(0, bottom, 1, 0.95), w_pad=2.0, h_pad=1.8)
            for extension in ("pdf", "png"):
                output = destination / (filename + "." + extension)
                fig.savefig(str(output), dpi=300, bbox_inches="tight")
                paths.append(str(output))
        finally:
            plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Offline final-run plots with sample-SD bands (no torch import).")
    parser.add_argument("--input", required=True, help="component_pilot_results.json from completed final runs.")
    parser.add_argument("--out", default=None, help="Output directory (default: result JSON directory).")
    args = parser.parse_args()
    try:
        paths = plot_results(args.input, out_dir=args.out)
    except (OSError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)


if __name__ == "__main__":
    main()

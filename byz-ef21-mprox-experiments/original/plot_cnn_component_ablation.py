"""Plot the complete five-seed nonconvex CNN component ablation, offline.

This module imports no training code or torch. Run it in a separate process
after training. Existing figures are never overwritten, and incomplete or
unpaired result files are rejected instead of silently dropping runs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ORDER = ("full", "polyak", "subgradient", "no_ef21")
STYLES = {
    "full": dict(color="#0072B2", linestyle="-", linewidth=2.1),
    "polyak": dict(color="#D55E00", linestyle="--", linewidth=1.8),
    "subgradient": dict(color="#009E73", linestyle="-.", linewidth=1.8),
    "no_ef21": dict(color="#CC79A7", linestyle=":", linewidth=2.0),
}


def _rounds(value, last, name):
    if (not isinstance(value, list) or not value
            or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
            or value != sorted(set(value)) or value[0] != 0 or value[-1] != last):
        raise ValueError(name + " must be strictly increasing integer rounds from 0 to T")
    return value


def _number(value, name, optional=False):
    if optional and value is None:
        return np.nan
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value < 0):
        raise ValueError(name + " must be a finite nonnegative number")
    return float(value)


def _records(run, key, rounds, name):
    records = run.get(key)
    if (not isinstance(records, list) or len(records) != len(rounds)
            or any(not isinstance(r, dict) or isinstance(r.get("round"), bool)
                   or not isinstance(r.get("round"), int) or r["round"] != t
                   for r, t in zip(records, rounds))):
        raise ValueError(name + "/" + key + " does not contain the configured rounds")
    return records


def validate_results(data):
    """Validate pairing/completeness; return protocol, labels and numeric arrays."""
    if not isinstance(data, dict) or data.get("status") != "complete":
        raise ValueError("A complete result manifest is required")
    protocol = data.get("protocol", {})
    if (protocol.get("experiment") != "nonconvex_cnn_component_ablation_v1"
            or protocol.get("model") != "cnn"):
        raise ValueError("This plotter requires the nonconvex CNN ablation protocol")
    seeds = protocol.get("final_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 5 or len(set(seeds)) != 5
            or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)):
        raise ValueError("Exactly five distinct paired integer seeds are required")
    last = protocol.get("final_rounds")
    if isinstance(last, bool) or not isinstance(last, int) or last < 1:
        raise ValueError("final_rounds must be a positive integer")
    evaluation = _rounds(protocol.get("evaluation_rounds"), last, "evaluation_rounds")
    diagnostics = _rounds(protocol.get("final_diagnostic_rounds"), last,
                          "final_diagnostic_rounds")
    if protocol.get("variant_order", list(ORDER)) != list(ORDER):
        raise ValueError("Unexpected variant order")
    labels = data.get("variants")
    if (not isinstance(labels, dict) or set(labels) != set(ORDER)
            or any(not isinstance(v, str) or not v.strip() for v in labels.values())
            or len(set(labels.values())) != 4):
        raise ValueError("The four variants need distinct display labels")
    arrays = {field: {variant: [] for variant in ORDER} for field in (
        "train_objective", "test_accuracy", "exact_zero_fraction", "near_zero_fraction",
        "compression_relative_error", "estimator_mse", "message_residual_mse")}
    for seed in seeds:
        runs = data.get("final_runs", {}).get(str(seed), {})
        if set(runs) != set(ORDER):
            raise ValueError("Missing or unexpected variants for seed " + str(seed))
        for variant in ORDER:
            run = runs[variant]
            name = "final_runs/{}/{}".format(seed, variant)
            if run.get("status") != "complete" or run.get("origin") != "new_training":
                raise ValueError(name + " must be a complete newly trained run")
            metrics = _records(run, "metrics", evaluation, name)
            probes = _records(run, "grad_diagnostics", diagnostics, name)
            series = {field: [] for field in arrays}
            for record in metrics:
                for field in ("train_objective", "test_accuracy", "exact_zero_fraction",
                              "near_zero_fraction"):
                    series[field].append(_number(record.get(field), name + "/" + field))
                for field in ("test_accuracy", "exact_zero_fraction", "near_zero_fraction"):
                    if series[field][-1] > 1:
                        raise ValueError(name + "/" + field + " must be in [0,1]")
                if series["exact_zero_fraction"][-1] > series["near_zero_fraction"][-1] + 1e-12:
                    raise ValueError(name + ": near-zero fraction is smaller than exact zeros")
                numerator = record.get("compression_error_sq_sum")
                denominator = record.get("compression_delta_sq_sum")
                ratio = record.get("compression_relative_error")
                if record["round"] == 0:
                    if any(value is not None for value in (numerator, denominator, ratio)):
                        raise ValueError(name + ": round-zero compression must be null")
                    series["compression_relative_error"].append(np.nan)
                else:
                    num = _number(numerator, name + "/compression_error_sq_sum")
                    den = _number(denominator, name + "/compression_delta_sq_sum")
                    if den == 0:
                        if num != 0 or ratio is not None:
                            raise ValueError(name + ": zero input energy needs zero error and null ratio")
                        series["compression_relative_error"].append(np.nan)
                    else:
                        val = _number(ratio, name + "/compression_relative_error")
                        if not np.isclose(val, num / den, rtol=1e-6, atol=1e-12):
                            raise ValueError(name + ": inconsistent compression error ratio")
                        series["compression_relative_error"].append(val)
            for probe in probes:
                series["estimator_mse"].append(_number(probe.get("estimator_mse"),
                                                        name + "/estimator_mse"))
                residual = probe.get("message_residual_mse", probe.get("tracking_mse"))
                series["message_residual_mse"].append(_number(residual,
                                                               name + "/message_residual_mse"))
            for field in arrays:
                arrays[field][variant].append(series[field])
    return protocol, labels, np.asarray(evaluation), np.asarray(diagnostics), arrays


def _moments(rows):
    values = np.asarray(rows, dtype=float)
    mask = np.isfinite(values)
    count = mask.sum(axis=0)
    mean = np.full(values.shape[1], np.nan)
    np.divide(np.where(mask, values, 0).sum(axis=0), count, out=mean, where=count > 0)
    variance = np.full(values.shape[1], np.nan)
    centered = np.where(mask, values - mean, 0)
    np.divide((centered ** 2).sum(axis=0), count - 1, out=variance, where=count > 1)
    return mean, np.sqrt(variance)


def _panel(ax, x, values, labels, ylabel, fraction=False, error=False):
    handles = []
    positive_band = True
    for variant in ORDER:
        mean, sd = _moments(values[variant])
        scale = 100.0 if fraction else 1.0
        mean, sd = mean * scale, sd * scale
        finite = np.isfinite(mean) & np.isfinite(sd)
        positive_band &= bool(np.all(mean[finite] - sd[finite] > 0)) and bool(finite.any())
        style = STYLES[variant]
        line, = ax.plot(x, mean, label=labels[variant], **style)
        ax.fill_between(x, mean - sd, mean + sd, color=style["color"], alpha=0.15,
                        linewidth=0)
        handles.append(line)
    # Keep the complete +/- SD band: never clip nonpositive bands to make log plots.
    if error and positive_band:
        ax.set_yscale("log")
    ax.set_xlabel("Communication round")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, x[-1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.5)
    return handles


def plot_results(path, out_dir=None):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    protocol, labels, evaluation, diagnostics, arrays = validate_results(data)
    destination = Path(out_dir).resolve() if out_dir else path.parent
    outputs = [destination / (stem + ext) for stem in (
        "cnn_component_ablation_performance", "cnn_component_ablation_mechanisms")
        for ext in (".pdf", ".png")]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite figures: " + ", ".join(existing))
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    smoke = "SMOKE CHECK: " if protocol.get("smoke", False) else ""
    footer = "Five paired seeds: {}. Mean +/- one sample SD (ddof=1). No smoothing.".format(
        ", ".join(map(str, protocol["final_seeds"])))
    specifications = (
        ("cnn_component_ablation_performance", (1, 2), (11.2, 4.5), (
            ("train_objective", evaluation, "(a) Common regularized training objective",
             "Cross-entropy + L1 penalty", False, False),
            ("test_accuracy", evaluation, "(b) Test accuracy", "Test accuracy (%)", True, False))),
        ("cnn_component_ablation_mechanisms", (2, 2), (11.2, 7.4), (
            ("exact_zero_fraction", evaluation, "(a) Parameter sparsity", "Exact-zero parameters (%)", True, False),
            ("estimator_mse", diagnostics, "(b) Gradient-estimator error", "Estimator MSE per coordinate", False, True),
            ("compression_relative_error", evaluation, "(c) Compression error", "Squared error / input energy", False, False),
            ("message_residual_mse", diagnostics, "(d) Message-estimator discrepancy",
             "Message residual MSE per coordinate", False, True))),
    )
    for stem, shape, size, panels in specifications:
        fig, axes = plt.subplots(*shape, figsize=size, squeeze=False)
        handles = None
        for ax, spec in zip(axes.flat, panels):
            field, x, title, ylabel, fraction, error = spec
            handles = _panel(ax, x, arrays[field], labels, ylabel, fraction, error)
            ax.set_title(title, fontsize=10.5)
        fig.suptitle(smoke + "Nonconvex L1-regularized CNN component ablation", y=0.99,
                     fontsize=12)
        fig.legend(handles, [labels[v] for v in ORDER], loc="upper center",
                   bbox_to_anchor=(0.5, 0.944), ncol=2, frameon=False, fontsize=9)
        fig.text(0.5, 0.015, footer, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.045, 1, 0.84 if shape[0] == 1 else 0.88))
        for suffix in (".pdf", ".png"):
            fig.savefig(str(destination / (stem + suffix)), dpi=220,
                        metadata={"Title": "Nonconvex CNN component ablation"})
        plt.close(fig)
    return [str(p) for p in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = plot_results(args.input, args.out)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, "Plotting failed: {}\n".format(error))
    for name in paths:
        print("Saved: " + name)
    return paths


if __name__ == "__main__":
    main()

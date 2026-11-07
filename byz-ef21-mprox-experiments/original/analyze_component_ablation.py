"""Read-only diagnostics for the completed, paired component ablation.

Writes new diagnostics only; it never trains a model or rewrites raw results.
Checkpoint sparsity refers to saved sampled history iterates, NOT final iterates.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


SOURCE_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (SOURCE_ROOT.parent / "runs_component_ablation" /
                 "mnist_linear_cwtm_ipm" / "component_ablation_results.json")
LABELS = {
    "full": "Full MPROX",
    "polyak": "Polyak momentum",
    "subgradient": "L1 subgradient",
    "random_contractive": "Contractive random-k",
}
STYLES = {
    "full": dict(color="#0072B2", linestyle="-", linewidth=1.8),
    "polyak": dict(color="#D55E00", linestyle="--", linewidth=1.7),
    "subgradient": dict(color="#009E73", linestyle="-.", linewidth=1.7),
    "random_contractive": dict(color="#CC79A7", linestyle=":", linewidth=1.9),
}
FIELDS = ("train_objective", "test_accuracy", "train_ce", "l1_norm", "l1_penalty")


def summary(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1))}


def load_results(path):
    raw_bytes = path.read_bytes()
    results = json.loads(raw_bytes.decode("utf-8"))
    config = results["config"]
    if config.get("model") != "linear":
        raise ValueError("These diagnostics require the linear component experiment.")
    seeds, epochs = config["seeds"], config["epochs"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two distinct paired seeds are required.")
    if set(results["variants"]) != set(LABELS):
        raise ValueError("Expected all four component variants.")
    arrays = {variant: {field: [] for field in FIELDS} for variant in LABELS}
    for seed in seeds:
        runs = results["runs"][str(seed)]
        hashes = [runs[variant].get("initialization_sha256") for variant in LABELS]
        if not hashes[0] or len(set(hashes)) != 1:
            raise ValueError("Initial models are not paired for seed {}.".format(seed))
        for variant in LABELS:
            run = runs[variant]
            records = run["metrics"]
            if (run.get("status") != "complete"
                    or [record["round"] for record in records] != list(range(epochs + 1))):
                raise ValueError("Incomplete run: {} / {}.".format(seed, variant))
            for field in FIELDS:
                values = np.asarray([record[field] for record in records], dtype=float)
                if not np.all(np.isfinite(values)):
                    raise ValueError("Non-finite metric: {} / {} / {}.".format(seed, variant, field))
                arrays[variant][field].append(values)
            if not np.allclose(
                arrays[variant]["train_objective"][-1],
                arrays[variant]["train_ce"][-1] + arrays[variant]["l1_penalty"][-1],
                rtol=1e-10, atol=1e-12,
            ):
                raise ValueError("The objective does not include the logged L1 penalty.")
            if not np.allclose(
                arrays[variant]["l1_penalty"][-1],
                config["prox_lam"] * arrays[variant]["l1_norm"][-1],
                rtol=1e-10, atol=1e-12,
            ):
                raise ValueError("The L1 penalty differs from lambda times the logged norm.")
    for variant in LABELS:
        for field in FIELDS:
            arrays[variant][field] = np.stack(arrays[variant][field])
    for variant in LABELS:
        if not np.allclose(
            arrays[variant]["train_objective"][:, 0], arrays["full"]["train_objective"][:, 0],
            rtol=0, atol=1e-12,
        ):
            raise ValueError("Paired initial objectives differ.")
    return results, arrays, hashlib.sha256(raw_bytes).hexdigest()


def checkpoint_sparsity(results, result_directory):
    """Load only trusted, locally generated checkpoints, explicitly onto CPU."""
    jobs = []
    for seed in results["config"]["seeds"]:
        paired_rounds = set()
        for variant in LABELS:
            run = results["runs"][str(seed)][variant]
            checkpoint_path = result_directory / run["sampled_output_checkpoint"]
            sampled_round = run["sampled_output_round"]
            paired_rounds.add(sampled_round)
            jobs.append({
                "seed": seed, "variant": variant, "sampled_round": sampled_round,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "logged_l1_norm_at_sampled_round": run["metrics"][sampled_round]["l1_norm"],
            })
        if len(paired_rounds) != 1:
            raise ValueError("Saved output rounds are not paired within seed {}.".format(seed))
    # Isolate CPU torch from Matplotlib's OpenMP runtime on Windows. No GPU
    # tensors, model execution, training, or raw-result writes occur in the worker.
    worker = r'''
import json
import math
import sys
import torch
rows = []
for job in json.load(sys.stdin):
    checkpoint = torch.load(job["checkpoint_path"], map_location="cpu", weights_only=True)
    if (checkpoint["seed"] != job["seed"] or checkpoint["variant"] != job["variant"]
            or checkpoint["sampled_output_round"] != job["sampled_round"]):
        raise ValueError("Checkpoint metadata does not match its raw run")
    state = checkpoint["model_state_dict"]
    vector = torch.cat([value.reshape(-1) for value in state.values()])
    biases = torch.cat([value.reshape(-1) for name, value in state.items() if name.endswith("bias")])
    if vector.device.type != "cpu":
        raise ValueError("Checkpoint analysis must remain on CPU")
    norm = float(vector.double().abs().sum())
    if not math.isclose(norm, job["logged_l1_norm_at_sampled_round"], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Checkpoint L1 norm does not match its sampled-round log")
    zero_count = int((vector == 0).sum())
    near_zero_count = int((vector.abs() <= 1e-5).sum())
    row = dict(job)
    row.update({
        "checkpoint_kind": "uniformly_sampled_history_iterate_NOT_final_iterate",
        "parameter_count": vector.numel(), "exact_zero_count": zero_count,
        "exact_zero_fraction": zero_count / vector.numel(),
        "abs_le_1e-5_count": near_zero_count,
        "abs_le_1e-5_fraction": near_zero_count / vector.numel(),
        "bias_parameter_count": biases.numel(),
        "bias_exact_zero_count": int((biases == 0).sum()), "l1_norm": norm,
    })
    rows.append(row)
print(json.dumps(rows, allow_nan=False))
'''
    process = subprocess.run(
        [sys.executable, "-B", "-c", worker], input=json.dumps(jobs),
        text=True, capture_output=True,
    )
    if process.returncode:
        raise RuntimeError("CPU checkpoint diagnostics failed:\n" + process.stderr)
    return json.loads(process.stdout)


def build_diagnostics(results, arrays, input_path, source_hash, early_rounds, sparsity):
    config = results["config"]
    epochs, seeds = config["epochs"], config["seeds"]
    rounds = np.arange(epochs + 1)
    baseline = arrays["full"]
    final_rows = []
    paired_per_seed = []
    curves, extrema = {}, {}
    initial_to_final_span = float(baseline["train_objective"][:, 0].mean()
                                  - baseline["train_objective"][:, -1].mean())
    for variant in LABELS:
        current = arrays[variant]
        difference_j = current["train_objective"] - baseline["train_objective"]
        difference_acc = 100 * (current["test_accuracy"] - baseline["test_accuracy"])
        row = {"variant": variant, "n_paired_seeds": len(seeds)}
        for label, values in (
            ("final_objective", current["train_objective"][:, -1]),
            ("final_accuracy_percent", 100 * current["test_accuracy"][:, -1]),
            ("final_train_ce", current["train_ce"][:, -1]),
            ("final_l1_norm", current["l1_norm"][:, -1]),
            ("final_l1_penalty", current["l1_penalty"][:, -1]),
            ("paired_delta_objective", difference_j[:, -1]),
            ("paired_delta_accuracy_pp", difference_acc[:, -1]),
            ("paired_delta_ce", current["train_ce"][:, -1] - baseline["train_ce"][:, -1]),
            ("paired_delta_l1_penalty", current["l1_penalty"][:, -1] - baseline["l1_penalty"][:, -1]),
        ):
            for statistic, value in summary(values).items():
                row[label + "_" + statistic] = value
        final_rows.append(row)
        for index, seed in enumerate(seeds):
            paired_per_seed.append({
                "seed": seed, "variant": variant,
                "delta_objective": float(difference_j[index, -1]),
                "delta_accuracy_pp": float(difference_acc[index, -1]),
            })
        curves[variant] = {
            "delta_objective_mean": difference_j.mean(0).tolist(),
            "delta_objective_sample_sd": difference_j.std(0, ddof=1).tolist(),
            "delta_accuracy_pp_mean": difference_acc.mean(0).tolist(),
            "delta_accuracy_pp_sample_sd": difference_acc.std(0, ddof=1).tolist(),
        }
        extrema[variant] = {}
        for name, difference in (("objective", difference_j), ("accuracy_pp", difference_acc)):
            mean = difference.mean(0)
            extrema[variant][name] = {
                "minimum_mean_delta": float(mean.min()), "minimum_round": int(mean.argmin()),
                "maximum_mean_delta": float(mean.max()), "maximum_round": int(mean.argmax()),
            }
    checkpoints = {}
    for point in sorted({0, 1, 10, 30, 50, 100, 200, 500, 750, epochs}):
        if point > epochs:
            continue
        checkpoints[str(point)] = {
            variant: {field: summary(arrays[variant][field][:, point]) for field in FIELDS}
            for variant in LABELS
        }
    diagnostics = {
        "input_result": str(input_path), "input_result_sha256": source_hash,
        "training_performed": False, "checkpoint_device": "cpu",
        "seeds": seeds, "rounds": rounds.tolist(), "baseline": "full",
        "difference_definition": "variant minus full, paired within the same seed",
        "bands": "one sample SD (ddof=1); difference bands use paired differences",
        "plot_ranges": {"objective": [0, epochs], "absolute_accuracy": [0, early_rounds],
                        "paired_differences": [0, epochs]},
        "single_step_soft_threshold_gamma_lambda": config["gamma"] * config["prox_lam"],
        "full_objective_initial_minus_final_span": initial_to_final_span,
        "full_final_penalty_fraction_of_mean_objective": (
            baseline["l1_penalty"][:, -1].mean() / baseline["train_objective"][:, -1].mean()),
        "final_summary": final_rows, "paired_final_per_seed": paired_per_seed,
        "selected_rounds": checkpoints, "paired_curve_extrema": extrema,
        "paired_curves": curves,
        "sparsity_note": (
            "Only sampled output iterates were saved. Sparsity rows use the actual paired sampled "
            "round for each seed; they MUST NOT be described as final-round sparsity."),
        "sampled_checkpoint_sparsity": sparsity,
        "interpretation_limits": [
            "No significance test or advantage claim is inferred from overlapping SD bands.",
            "This task alone does not establish STORM or proximal superiority.",
            "Identical coordinate budgets and alpha do not imply identical realized compression errors.",
            "Polyak uses one gradient per update; other variants use two.",
        ],
    }
    return diagnostics, final_rows, paired_per_seed


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_figure(results, arrays, early_rounds, destination):
    epochs, seeds = results["config"]["epochs"], results["config"]["seeds"]
    rounds = np.arange(epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))
    try:
        handles = []
        for variant in LABELS:
            style = STYLES[variant]
            for ax, field, scale, limit in (
                (axes[0, 0], "train_objective", 1, epochs),
                (axes[0, 1], "test_accuracy", 100, early_rounds),
            ):
                matrix = scale * arrays[variant][field][:, :limit + 1]
                mean, sd = matrix.mean(0), matrix.std(0, ddof=1)
                line, = ax.plot(rounds[:limit + 1], mean, label=LABELS[variant], **style)
                ax.fill_between(rounds[:limit + 1], mean - sd, mean + sd,
                                color=style["color"], alpha=0.13, linewidth=0)
                if ax is axes[0, 0]:
                    handles.append(line)
            if variant == "full":
                continue
            for ax, field, scale in (
                (axes[1, 0], "train_objective", 1),
                (axes[1, 1], "test_accuracy", 100),
            ):
                difference = scale * (arrays[variant][field] - arrays["full"][field])
                mean, sd = difference.mean(0), difference.std(0, ddof=1)
                ax.plot(rounds, mean, label=LABELS[variant], **style)
                ax.fill_between(rounds, mean - sd, mean + sd,
                                color=style["color"], alpha=0.14, linewidth=0)
        titles = (
            "(a) Objective: all rounds 0-{}".format(epochs),
            "(b) Accuracy: early rounds 0-{}".format(early_rounds),
            "(c) Paired objective difference: all rounds",
            "(d) Paired accuracy difference: all rounds",
        )
        ylabels = ("Honest-client CE + L1", "Test accuracy (%)",
                   "Objective difference (variant - Full)", "Accuracy difference (percentage points)")
        for index, ax in enumerate(axes.flat):
            ax.set_title(titles[index], fontsize=11)
            ax.set_ylabel(ylabels[index], fontsize=10)
            ax.set_xlabel("Communication round", fontsize=10)
            ax.set_xlim(0, early_rounds if index == 1 else epochs)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.tick_params(labelsize=9)
            ax.grid(alpha=0.23, linewidth=0.5)
            if index >= 2:
                ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=0)
        fig.suptitle("Component diagnostics: MNIST linear / CWTM / IPM", fontsize=13, y=0.99)
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 0.065), fontsize=10)
        caption = (
            "{} paired seeds ({}). Shading: +/-1 sample SD (ddof=1); no smoothing.\n"
            "Panels (c,d) subtract Full within each seed before averaging. Only panel (b) uses an early window."
        ).format(len(seeds), ", ".join(map(str, seeds)))
        fig.text(0.5, 0.014, caption, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, 0.13, 1, 0.96), h_pad=2.3, w_pad=2.2)
        paths = []
        for extension in ("pdf", "png"):
            path = destination / ("component_diagnostics." + extension)
            fig.savefig(str(path), dpi=250, bbox_inches="tight")
            paths.append(path)
        return paths
    finally:
        plt.close(fig)


def analyze(input_path=DEFAULT_INPUT, out_dir=None, early_rounds=200):
    input_path = Path(input_path).resolve()
    results, arrays, source_hash = load_results(input_path)
    early_rounds = min(early_rounds, results["config"]["epochs"])
    if early_rounds < 1:
        raise ValueError("The early window must include at least one update.")
    sparsity = checkpoint_sparsity(results, input_path.parent)
    diagnostics, final_rows, paired_per_seed = build_diagnostics(
        results, arrays, input_path, source_hash, early_rounds, sparsity,
    )
    destination = Path(out_dir).resolve() if out_dir is not None else input_path.parent / "diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / "component_diagnostics.json",
             destination / "paired_final_summary.csv",
             destination / "paired_final_per_seed.csv",
             destination / "sampled_checkpoint_sparsity_NOT_FINAL.csv"]
    paths[0].write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_csv(paths[1], final_rows)
    write_csv(paths[2], paired_per_seed)
    write_csv(paths[3], sparsity)
    paths.extend(draw_figure(results, arrays, early_rounds, destination))
    # Prove that generating diagnostics did not alter the original result file.
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("The raw result changed during read-only diagnostics.")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--early_rounds", type=int, default=200)
    args = parser.parse_args()
    for path in analyze(args.input, args.out, args.early_rounds):
        print("Saved: {}".format(path))


if __name__ == "__main__":
    main()

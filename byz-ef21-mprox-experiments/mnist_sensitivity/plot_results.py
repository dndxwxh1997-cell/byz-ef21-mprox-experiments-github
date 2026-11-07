"""Export and redraw completed MNIST sensitivity studies without torch.

One experiment configuration can appear in several studies: its three runs
are read and exported once, while the final sensitivity tables retain the
explicit per-study references.  Curves show seed means and sample SD (ddof=1).
Communication curves pair identical evaluated rounds, using mean B_T as x;
they do not interpolate onto common communication budgets.

This file performs no work until main()/export_results() is called.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from communication import FirstObservedTargets, TARGET_METRICS


REQUIRED_METRICS = (
    "train_objective", "train_ce", "l1_norm", "l1_penalty", "test_accuracy",
    "test_ce", "exact_zero_fraction", "wall_seconds", "algorithm_seconds",
)
OPTIONAL_METRICS = (
    "accuracy_observed_wall_seconds", "test_seconds", "train_evaluation_seconds",
    "gradient_samples_per_client_cumulative", "communication_B_T_bits",
    "communication_cumulative_total_bits", "communication_cumulative_honest_bits",
    "communication_cumulative_byzantine_bits",
)
DEFAULT_STYLE = {
    "shade_alpha": 0.16,
    "accuracy_ylim": [0, 1],
    "level_styles": [
        {"color": "#0072B2", "linestyle": "-", "linewidth": 1.8},
        {"color": "#D55E00", "linestyle": "--", "linewidth": 1.8},
        {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8},
    ],
    "final_style": {"color": "#9467BD", "marker": "o", "linewidth": 1.7,
                    "capsize": 3},
    "studies": {},
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _safe_id(value, name):
    if (not isinstance(value, str) or not value
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for c in value)):
        raise ValueError(name + " must be a nonempty safe identifier")
    return value


def _within_run(run_dir, value, name):
    path = Path(value)
    path = (path if path.is_absolute() else run_dir / path).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except ValueError:
        raise ValueError(name + " must remain inside its seed directory")
    return path


def _number(value, name, nullable=False):
    if (value is None or value == "") and nullable:
        return np.nan
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(name + " must be finite")
    return number


def _value_text(value):
    if isinstance(value, (dict, list)) or value is None:
        return json.dumps(value, sort_keys=True)
    return str(value)


def _write_csv(path, fields, records):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {}
            for name in fields:
                value = record.get(name)
                if value is None or (isinstance(value, (float, np.floating))
                                     and not np.isfinite(value)):
                    row[name] = ""
                elif isinstance(value, (float, np.floating)):
                    row[name] = format(float(value), ".17g")
                elif isinstance(value, bool):
                    row[name] = "true" if value else "false"
                else:
                    row[name] = value
            writer.writerow(row)


def load_results(input_path):
    manifest_path = Path(input_path).resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    manifest = _json(manifest_path)
    if (manifest.get("schema") != "mnist_sensitivity_v1"
            or manifest.get("status") != "complete"):
        raise ValueError("A completed mnist_sensitivity_v1 manifest is required")
    seeds = manifest.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(seed) is not int for seed in seeds)):
        raise ValueError("Exactly three distinct paired integer seeds are required")
    studies = manifest.get("studies")
    configurations = manifest.get("configurations")
    if not isinstance(studies, list) or len(studies) != 5:
        raise ValueError("The five sensitivity studies are required")
    if not isinstance(configurations, list) or len(configurations) != 12:
        raise ValueError("The complete protocol contains twelve unique configurations")
    config_by_id = {}
    for config in configurations:
        cid = _safe_id(config.get("id"), "configuration id")
        if cid in config_by_id or not isinstance(config.get("settings"), dict):
            raise ValueError("Duplicate configuration or missing settings: " + cid)
        config_by_id[cid] = config
    study_ids, used_ids = set(), set()
    for study in studies:
        sid = _safe_id(study.get("id"), "study id")
        if sid in study_ids:
            raise ValueError("Duplicate study id")
        study_ids.add(sid)
        points = study.get("points")
        if not isinstance(points, list) or len(points) != 3:
            raise ValueError("Each study must contain three points")
        seen = set()
        for point in points:
            cid = point.get("config_id")
            if cid not in config_by_id or cid in seen:
                raise ValueError("Invalid or duplicate configuration reference in " + sid)
            if not isinstance(point.get("label"), str) or "value" not in point:
                raise ValueError("Study points need label, value and config_id")
            seen.add(cid)
            used_ids.add(cid)
    if used_ids != set(config_by_id):
        raise ValueError("Every configuration must be referenced by a study")
    protocol = manifest.get("protocol", {})
    rounds_expected = int(protocol["rounds"])
    eval_every = int(protocol["eval_every"])
    if rounds_expected <= 0 or eval_every <= 0:
        raise ValueError("Invalid round/evaluation configuration")
    expected_rounds = list(range(0, rounds_expected + 1, eval_every))
    if expected_rounds[-1] != rounds_expected:
        expected_rounds.append(rounds_expected)
    n_clients = int(protocol.get("n_clients", protocol.get("clients", 20)))
    targets = manifest.get("target_accuracies", protocol.get("target_accuracies", []))
    record_comm_curve = bool(manifest.get(
        "record_comm_curve", protocol.get("record_comm_curve", True)))
    arrays = {name: [] for name in REQUIRED_METRICS + OPTIONAL_METRICS}
    source_hashes = {str(manifest_path): _sha(manifest_path)}
    raw_rows, target_rows, run_indices = [], [], {}
    initializations, partitions_by_config = {}, {}
    for config in configurations:
        cid = config["id"]
        config_arrays = {name: [] for name in arrays}
        for seed in seeds:
            run_dir = manifest_path.parent / "runs" / cid / ("seed_" + str(seed))
            index_path = run_dir / "result.json"
            index = _json(index_path)
            if index.get("status") != "complete":
                raise ValueError("Incomplete run: " + str(index_path))
            if index.get("seed", seed) != seed or index.get("config_id", cid) != cid:
                raise ValueError("Run identity differs from path: " + str(index_path))
            if (index.get("protocol_sha256") is not None
                    and index["protocol_sha256"] != manifest.get("protocol_sha256")):
                raise ValueError("Run protocol differs from experiment manifest")
            init = index.get("initialization_sha256")
            partition = index.get("partition_arrays_sha256", index.get("partition_sha256"))
            if not isinstance(init, str) or not isinstance(partition, str):
                raise ValueError("Each run must record initialization and partition hashes")
            if seed in initializations and initializations[seed] != init:
                raise ValueError("Initialization differs for paired seed " + str(seed))
            initializations[seed] = init
            if cid in partitions_by_config and partitions_by_config[cid] != partition:
                raise ValueError("Partition differs across seeds for " + cid)
            partitions_by_config[cid] = partition
            metrics_path = _within_run(run_dir, index["metrics_file"], "metrics_file")
            source_hashes[str(index_path.resolve())] = _sha(index_path)
            source_hashes[str(metrics_path)] = _sha(metrics_path)
            with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            if [int(row["round"]) for row in rows] != expected_rounds:
                raise ValueError("Missing, reordered or extra evaluation rounds: " + str(metrics_path))
            tracker = FirstObservedTargets(targets)
            for row in rows:
                for name in ("test_accuracy", "exact_zero_fraction"):
                    value = _number(row.get(name), name)
                    if not 0 <= value <= 1:
                        raise ValueError(name + " must be a fraction in [0,1]")
                raw_rows.append(dict(row, config_id=cid, seed=seed))
                if targets:
                    tracker.observe(dict(row, round=int(row["round"])))
            for name in arrays:
                values = [_number(row.get(name), name, nullable=name in OPTIONAL_METRICS)
                          for row in rows]
                if name in REQUIRED_METRICS and any(value < 0 for value in values):
                    raise ValueError("Negative " + name)
                config_arrays[name].append(values)
            records = tracker.records()
            for record in records:
                target_rows.append(dict(config_id=cid, seed=seed, **record))
            if "targets" in index and index["targets"] != records:
                raise ValueError("Saved targets differ from metric observations")
            if index.get("target_file"):
                target_path = _within_run(run_dir, index["target_file"], "target_file")
                if _json(target_path) != records:
                    raise ValueError("Saved target file differs from metric observations")
                source_hashes[str(target_path)] = _sha(target_path)
            run_indices[(cid, seed)] = index
        for name in arrays:
            arrays[name].append(config_arrays[name])
    shared_ids = {point["config_id"] for study in studies[:4] for point in study["points"]}
    if len({partitions_by_config[cid] for cid in shared_ids}) != 1:
        raise ValueError("The first four studies must reuse one data partition")
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in arrays.items()}
    if record_comm_curve or targets:
        comm = arrays["communication_B_T_bits"]
        total = arrays["communication_cumulative_total_bits"]
        if (not np.isfinite(comm).all() or np.any(comm < 0)
                or np.any(np.diff(comm, axis=-1) < 0) or not np.all(comm[..., 0] == 0)):
            raise ValueError("Communication must be finite, monotonic, nonnegative and start at zero")
        if (not np.isfinite(total).all()
                or not np.allclose(comm, total / n_clients, rtol=0, atol=1e-8)):
            raise ValueError("B_T differs from cumulative uploaded bits divided by total n")
    return dict(manifest=manifest, manifest_path=manifest_path, protocol=protocol,
                studies=studies, configurations=configurations, config_by_id=config_by_id,
                config_positions={config["id"]: i for i, config in enumerate(configurations)},
                seeds=seeds, rounds=np.asarray(expected_rounds, dtype=np.int64), arrays=arrays,
                raw_rows=raw_rows, target_rows=target_rows, targets=targets,
                run_indices=run_indices, record_comm_curve=record_comm_curve,
                source_hashes=source_hashes)


def _read_style(path, studies):
    style = json.loads(json.dumps(DEFAULT_STYLE))
    if path is not None:
        supplied = _json(path)
        for name in ("shade_alpha", "accuracy_ylim", "level_styles", "final_style"):
            if name in supplied:
                style[name] = supplied[name]
        style["studies"] = supplied.get("studies", {})
    if not 0 <= float(style["shade_alpha"]) <= 1:
        raise ValueError("shade_alpha must be in [0,1]")
    limits = style["accuracy_ylim"]
    if (not isinstance(limits, list) or len(limits) != 2
            or not all(math.isfinite(float(v)) for v in limits)
            or float(limits[0]) >= float(limits[1])):
        raise ValueError("accuracy_ylim must contain two ordered finite values")
    style["accuracy_ylim"] = [float(v) for v in limits]
    if len(style["level_styles"]) != 3:
        raise ValueError("Three level_styles are required")
    if set(style["studies"]).difference(study["id"] for study in studies):
        raise ValueError("Unknown study style id")
    for overrides in style["studies"].values():
        if "point_labels" in overrides and len(overrides["point_labels"]) != 3:
            raise ValueError("Each point_labels override must contain three labels")
        if "level_styles" in overrides and len(overrides["level_styles"]) > 3:
            raise ValueError("At most three per-study level styles are supported")
    return style


def _curve_rows(loaded):
    for ci, config in enumerate(loaded["configurations"]):
        moments = {name: (values[ci].mean(axis=0), values[ci].std(axis=0, ddof=1))
                   for name, values in loaded["arrays"].items() if np.isfinite(values[ci]).all()}
        for ti, round_number in enumerate(loaded["rounds"]):
            row = dict(config_id=config["id"], round=int(round_number), n_seeds=len(loaded["seeds"]))
            for name, (mean, sd) in moments.items():
                row[name + "_mean"], row[name + "_sd"] = mean[ti], sd[ti]
            yield row


def _final_rows(loaded, summary):
    for study in loaded["studies"]:
        for pi, point in enumerate(study["points"]):
            cid = point["config_id"]
            ci = loaded["config_positions"][cid]
            base = dict(study=study["id"], study_label=study.get("label", study["id"]),
                        point_index=pi, point_label=point["label"],
                        point_value=_value_text(point["value"]), config_id=cid,
                        round=int(loaded["rounds"][-1]))
            if summary:
                row = dict(base, n_seeds=len(loaded["seeds"]))
                for name, values in loaded["arrays"].items():
                    final = values[ci, :, -1]
                    if np.isfinite(final).all():
                        row[name + "_mean"] = float(final.mean())
                        row[name + "_sd"] = float(final.std(ddof=1))
                yield row
            else:
                for si, seed in enumerate(loaded["seeds"]):
                    row = dict(base, seed=seed)
                    for name, values in loaded["arrays"].items():
                        value = values[ci, si, -1]
                        row[name] = value if np.isfinite(value) else None
                    yield row


def _target_summary_rows(loaded):
    for config in loaded["configurations"]:
        for target in sorted(float(t) for t in loaded["targets"]):
            selected = [row for row in loaded["target_rows"]
                        if row["config_id"] == config["id"] and row["target_accuracy"] == target]
            reached = [row for row in selected if row["reached"]]
            row = dict(config_id=config["id"], target_accuracy=target, n_seeds=len(selected),
                       reached_seeds=len(reached), reached_fraction=len(reached) / len(selected),
                       summary_condition="conditional_on_reaching_target")
            for name in ("first_observed_round",) + TARGET_METRICS:
                values = [record[name] for record in reached if record.get(name) is not None]
                row[name + "_mean_reached_only"] = None if not values else float(np.mean(values))
                row[name + "_sd_reached_only"] = (None if len(values) < 2
                                                     else float(np.std(values, ddof=1)))
            yield row


def _save(fig, out, stem):
    for extension in ("pdf", "png"):
        fig.savefig(out / (stem + "." + extension), dpi=300, facecolor="white")
    plt.close(fig)


def _configure_fonts():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42})


def _finish_axis(ax):
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontweight("bold")


def _study_options(study, style):
    return style["studies"].get(study["id"], {})


def _point_axis(ax, study, style):
    points = study["points"]
    options = _study_options(study, style)
    scale = options.get("xscale", study.get("xscale", "linear"))
    if scale != "categorical" and all(isinstance(p["value"], (int, float)) and not isinstance(p["value"], bool)
           and math.isfinite(float(p["value"])) for p in points):
        x = np.asarray([float(p["value"]) for p in points])
    else:
        x = np.arange(len(points), dtype=np.float64)
    if scale not in ("linear", "log", "categorical") or (scale == "log" and np.any(x <= 0)):
        raise ValueError("Invalid final-plot x scale for " + study["id"])
    ax.set_xscale("linear" if scale == "categorical" else scale)
    ax.set_xticks(x)
    ax.set_xticklabels(options.get("point_labels", [p["label"] for p in points]))
    ax.set_xlabel(options.get("xlabel", study.get("xlabel", study.get("label", study["id"]))))
    return x


def _plot_final_sensitivity(loaded, out, style):
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.13,
                        wspace=0.30, hspace=0.55)
    for ax, study in zip(axes.flat, loaded["studies"]):
        x = _point_axis(ax, study, style)
        final = np.asarray([loaded["arrays"]["test_accuracy"][
            loaded["config_positions"][point["config_id"]], :, -1] for point in study["points"]])
        ax.errorbar(x, final.mean(axis=1), yerr=final.std(axis=1, ddof=1),
                    **style["final_style"])
        ax.set_title(study.get("label", study["id"]))
        ax.set_ylabel("Final Test Accuracy")
        ax.set_ylim(*style["accuracy_ylim"])
        _finish_axis(ax)
    axes.flat[-1].axis("off")
    fig.text(0.84, 0.29, "Byz-EF21-MPROX\nRFA + IPM\n3 paired seeds\nError bars: sample SD",
             ha="center", va="center", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.025, "Final observed round; no smoothing or interpolation. Matching reference runs are reused.",
             ha="center", fontsize=9, fontweight="bold")
    _save(fig, out, "sensitivity_final_accuracy")


def _plot_curves(loaded, out, style, communication=False):
    _configure_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.13,
                        wspace=0.30, hspace=0.55)
    for ax, study in zip(axes.flat, loaded["studies"]):
        options = _study_options(study, style)
        for pi, point in enumerate(study["points"]):
            ci = loaded["config_positions"][point["config_id"]]
            accuracy = loaded["arrays"]["test_accuracy"][ci]
            ymean, ysd = accuracy.mean(axis=0), accuracy.std(axis=0, ddof=1)
            x = (loaded["arrays"]["communication_B_T_bits"][ci].mean(axis=0) / 1e6
                 if communication else loaded["rounds"])
            entry = dict(style["level_styles"][pi])
            overrides = options.get("level_styles", [])
            if pi < len(overrides):
                entry.update(overrides[pi])
            label = options.get("point_labels", [p["label"] for p in study["points"]])[pi]
            ax.fill_between(x, ymean - ysd, ymean + ysd, color=entry["color"],
                            alpha=float(style["shade_alpha"]), linewidth=0)
            ax.plot(x, ymean, label=label, **entry)
        ax.set_title(study.get("label", study["id"]))
        ax.set_ylabel("Test Accuracy")
        ax.set_xlabel("Mbit/client" if communication else "round")
        ax.set_ylim(*style["accuracy_ylim"])
        if not communication:
            ax.set_xlim(0, int(loaded["rounds"][-1]))
        ax.legend(loc="best", fontsize=8, frameon=False)
        _finish_axis(ax)
    axes.flat[-1].axis("off")
    note = "Byz-EF21-MPROX; RFA + IPM; 3 paired seeds; mean +/- one sample SD. No smoothing."
    if communication:
        note += " Mean B_T at matching rounds."
    fig.text(0.5, 0.025, note, ha="center", fontsize=8, fontweight="bold")
    _save(fig, out, "test_accuracy_vs_" + ("communication" if communication else "round"))


def _plot_regularization_sparsity(loaded, out, style):
    candidates = [study for study in loaded["studies"] if study["id"].lower() in
                  ("regularization", "regularization_strength", "lambda", "l1_lambda")]
    if not candidates:
        return
    study = candidates[0]
    _configure_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.22, wspace=0.32)
    for ax, name, ylabel in zip(axes, ("test_accuracy", "exact_zero_fraction"),
                                ("Final Test Accuracy", "Exact-zero parameter fraction")):
        x = _point_axis(ax, study, style)
        values = np.asarray([loaded["arrays"][name][
            loaded["config_positions"][point["config_id"]], :, -1] for point in study["points"]])
        ax.errorbar(x, values.mean(axis=1), yerr=values.std(axis=1, ddof=1), **style["final_style"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(*(style["accuracy_ylim"] if name == "test_accuracy" else [0, 1]))
        _finish_axis(ax)
    fig.text(0.5, 0.025, "3 paired seeds; error bars: sample SD. Different lambda values define different objectives.",
             ha="center", fontsize=8, fontweight="bold")
    _save(fig, out, "regularization_accuracy_and_sparsity")


def _fields(records, prefix):
    return list(prefix) + sorted(set().union(*(set(row) for row in records)).difference(prefix))


def export_results(input_path, output_path=None, style_path=None):
    loaded = load_results(input_path)
    out = (Path(output_path).resolve() if output_path is not None
           else loaded["manifest_path"].parent / "figures")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty output directory: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    style = _read_style(style_path, loaded["studies"])
    raw, summaries = loaded["raw_rows"], list(_curve_rows(loaded))
    final_raw, final_summary = list(_final_rows(loaded, False)), list(_final_rows(loaded, True))
    _write_csv(out / "metrics_long.csv", _fields(raw, ["config_id", "seed", "round"]), raw)
    _write_csv(out / "metrics_mean_sd.csv", _fields(summaries, ["config_id", "round", "n_seeds"]), summaries)
    final_prefix = ["study", "study_label", "point_index", "point_label", "point_value", "config_id"]
    _write_csv(out / "sensitivity_final_by_seed.csv", _fields(final_raw, final_prefix), final_raw)
    _write_csv(out / "sensitivity_final_mean_sd.csv", _fields(final_summary, final_prefix), final_summary)
    payload = dict(round=loaded["rounds"], seed=np.asarray(loaded["seeds"], dtype=np.int64),
                   config_id=np.asarray([config["id"] for config in loaded["configurations"]]),
                   study_id=np.asarray([study["id"] for study in loaded["studies"]]),
                   study_point_config_id=np.asarray([[p["config_id"] for p in s["points"]] for s in loaded["studies"]]),
                   study_point_label=np.asarray([[p["label"] for p in s["points"]] for s in loaded["studies"]]),
                   study_point_value_json=np.asarray([[json.dumps(p["value"]) for p in s["points"]] for s in loaded["studies"]]))
    payload.update(loaded["arrays"])
    np.savez_compressed(str(out / "curve_arrays.npz"), **payload)
    if loaded["target_rows"]:
        records = loaded["target_rows"]
        summary = list(_target_summary_rows(loaded))
        _write_csv(out / "targets_by_seed.csv", _fields(records, ["config_id", "seed", "target_accuracy"]), records)
        _write_csv(out / "targets_summary.csv", _fields(summary, ["config_id", "target_accuracy"]), summary)
    _plot_final_sensitivity(loaded, out, style)
    _plot_curves(loaded, out, style)
    if loaded["record_comm_curve"]:
        _plot_curves(loaded, out, style, communication=True)
    _plot_regularization_sparsity(loaded, out, style)
    (out / "plot_style.json").write_text(json.dumps(style, indent=2) + "\n", encoding="utf-8")
    (out / "configuration_settings.json").write_text(json.dumps(dict(
        configurations=loaded["configurations"], studies=loaded["studies"]), indent=2) + "\n", encoding="utf-8")
    for path, digest in loaded["source_hashes"].items():
        if _sha(path) != digest:
            raise ValueError("An input changed during export: " + path)
    provenance = dict(
        schema="mnist_sensitivity_export_v1", input=str(loaded["manifest_path"]),
        source_sha256=loaded["source_hashes"], plot_script_sha256=_sha(Path(__file__).resolve()),
        unique_configuration_count=len(loaded["configurations"]), unique_run_count=len(loaded["run_indices"]),
        raw_metric_rows=len(raw), mean_sd_rows=len(summaries),
        final_study_seed_rows=len(final_raw), final_study_summary_rows=len(final_summary),
        shared_reference_run_handling="unique run read once; repeated only as explicit study references",
        communication_formula="B_T = sum_{t=1}^T sum_{i in A_t} b_ti / n",
        communication_unit="bits/client", communication_plot_unit="Mbit/client (10^6 bits)",
        initialization_in_B_T=False, communication_curve_recorded=loaded["record_comm_curve"],
        communication_curve_alignment="cross-seed means at identical observed rounds",
        sample_sd_ddof=1, interpolation=False, smoothing=False,
        target_summary_condition="reached seeds only; reached count always reported",
        objective_interpretation="lambda sensitivity changes the objective; compare accuracy and sparsity, not objective magnitudes across lambda",
        heterogeneity_control="separate balanced-disjoint IID control; other four studies reuse the legacy partition",
        output_sha256={p.name: _sha(p) for p in out.iterdir() if p.is_file()})
    (out / "export_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (out / "REDRAW_INSTRUCTIONS.txt").write_text(
        "Copy and edit plot_style.json, then use a NEW output directory:\n"
        "python plot_results.py --input PATH_TO_MANIFEST --style edited_style.json --out NEW_DIRECTORY\n"
        "The plotting program needs numpy, matplotlib, communication.py and the original result tree; no torch/data/GPU.\n"
        "metrics_long/metrics_mean_sd use each unique configuration once. sensitivity_final_* explicitly reference study points.\n"
        "NPZ axes: configuration, paired seed, evaluation round. study_point_config_id maps plots to that axis.\n"
        "Accuracy and exact-zero fractions use [0,1]. Communication is B_T in bits/client; figures use decimal Mbit/client.\n"
        "Communication curves pair identical evaluation rounds; they do not interpolate onto equal budgets.\n"
        "Different lambda values define different objectives; the objective logs are retained without a cross-lambda ranking plot.\n"
        "Error bars and shadows use sample SD (ddof=1), not standard error. No smoothing.\n",
        encoding="utf-8")
    print(json.dumps(dict(output=str(out), unique_runs=len(loaded["run_indices"]),
                          raw_rows=len(raw), mean_sd_rows=len(summaries),
                          communication_curve=loaded["record_comm_curve"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed manifest.json or its directory")
    parser.add_argument("--out", type=Path, help="New/empty output directory (default: experiment/figures)")
    parser.add_argument("--style", type=Path, help="Optional edited style JSON")
    args = parser.parse_args()
    export_results(args.input, args.out, args.style)


if __name__ == "__main__":
    main()

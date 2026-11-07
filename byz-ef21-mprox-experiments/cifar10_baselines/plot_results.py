"""Redraw completed CIFAR-10 / ResNet-20 baseline comparisons without importing torch.

Communication data use B_T = total training-upload bits / total client count.
Curves pair the same evaluation rounds across seeds. For communication plots,
the x coordinate is mean B_T at that paired round; y shading is sample SD.
No interpolation, smoothing or unobserved threshold crossings are introduced.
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


METHODS = ("br_csgd", "br_diana", "byz_vr_marina", "byz_ef21_sgdm", "byz_ef21_mprox")
AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF", "ALIE")
DEFAULT_STYLE = {
    "shade_alpha": 0.15,
    "methods": {
        "br_csgd": {"color": "#0072B2", "linestyle": "-", "linewidth": 1.6,
                    "label": "BR-CSGD"},
        "br_diana": {"color": "#E69F00", "linestyle": "--", "linewidth": 1.6,
                     "label": "BR-DIANA"},
        "byz_vr_marina": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.6,
                          "label": "Byz-VR-MARINA"},
        "byz_ef21_sgdm": {"color": "#D55E00", "linestyle": ":", "linewidth": 1.8,
                          "label": "Byz-EF21-SGDM"},
        "byz_ef21_mprox": {"color": "#9467BD", "linestyle": "-", "linewidth": 1.8,
                           "label": "Byz-EF21-MPROX"},
    },
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _number(value, field, nullable=False):
    if (value is None or value == "") and nullable:
        return np.nan
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("{} must be finite".format(field))
    return number


def _write_csv(path, fields, records):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {}
            for field in fields:
                value = record.get(field)
                if value is None or (isinstance(value, (float, np.floating))
                                     and not np.isfinite(value)):
                    row[field] = ""
                elif isinstance(value, (float, np.floating)):
                    row[field] = format(float(value), ".17g")
                elif isinstance(value, bool):
                    row[field] = "true" if value else "false"
                else:
                    row[field] = value
            writer.writerow(row)


def load_results(input_path):
    manifest_path = Path(input_path).resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    manifest = _json(manifest_path)
    if (manifest.get("schema") != "cifar10_resnet20_baselines_v1"
            or manifest.get("status") != "complete"):
        raise ValueError("A completed CIFAR-10/ResNet-20 manifest is required")
    seeds = manifest.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(seed) is not int for seed in seeds)):
        raise ValueError("Exactly three distinct paired integer seeds are required")
    methods = manifest.get("methods")
    if list(methods or []) != list(METHODS):
        raise ValueError("The five expected baseline methods are required")
    entries = manifest.get("groups")
    if not isinstance(entries, list) or len(entries) != 8:
        raise ValueError("Exactly eight aggregation/attack entries are required")
    by_pair = {}
    for entry in entries:
        pair = (entry.get("aggregator"), entry.get("attack"))
        if pair[0] not in AGGREGATORS or pair[1] not in ATTACKS or pair in by_pair:
            raise ValueError("Unexpected or duplicate aggregation/attack pair")
        identifier = entry.get("id")
        if (not isinstance(identifier, str) or not identifier
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                       for c in identifier)):
            raise ValueError("Each group needs a safe id")
        by_pair[pair] = entry
    groups = [by_pair[(a, b)] for a in AGGREGATORS for b in ATTACKS]
    # The standalone runner freezes settings under "protocol"; retain config
    # as a reader fallback for earlier copies of this export interface.
    settings = manifest.get("protocol", manifest.get("config", {}))
    targets = manifest.get("target_accuracies", settings.get("target_accuracies", []))
    expected_final_round = manifest.get("rounds", settings.get("rounds"))
    record_comm_curve = bool(manifest.get(
        "record_comm_curve", settings.get("record_comm_curve", False)))
    required = ("train_objective", "test_accuracy", "wall_seconds", "algorithm_seconds")
    optional = ("bn_calibration_seconds", "test_seconds", "communication_B_T_bits",
                "communication_cumulative_total_bits")
    arrays = {name: [] for name in required + optional}
    raw_rows, target_rows, source_hashes = [], [], {str(manifest_path): _sha(manifest_path)}
    rounds = None
    initializations = {}
    partitions = set()
    for group in groups:
        group_arrays = {name: [] for name in arrays}
        for method in METHODS:
            method_arrays = {name: [] for name in arrays}
            for seed in seeds:
                run_dir = manifest_path.parent / "runs" / group["id"] / method / ("seed_" + str(seed))
                index_path = run_dir / "result.json"
                index = _json(index_path)
                if index.get("status") != "complete":
                    raise ValueError("Incomplete run: " + str(index_path))
                if index.get("seed", seed) != seed or index.get("method", method) != method:
                    raise ValueError("Run identity differs from path: " + str(index_path))
                metrics_file = Path(index.get("metrics_file", "metrics.csv"))
                metrics_file = (metrics_file if metrics_file.is_absolute()
                                else run_dir / metrics_file).resolve()
                try:
                    metrics_file.relative_to(run_dir.resolve())
                except ValueError:
                    raise ValueError("metrics_file must remain within its seed directory")
                source_hashes[str(index_path.resolve())] = _sha(index_path)
                source_hashes[str(metrics_file)] = _sha(metrics_file)
                with metrics_file.open(newline="", encoding="utf-8-sig") as stream:
                    rows = list(csv.DictReader(stream))
                run_rounds = [int(row["round"]) for row in rows]
                if (not run_rounds or run_rounds[0] != 0
                        or run_rounds != sorted(set(run_rounds))):
                    raise ValueError("Metric rows must start at zero and strictly increase")
                if expected_final_round is not None and run_rounds[-1] != int(expected_final_round):
                    raise ValueError("Completed run does not reach the configured final round")
                if rounds is None:
                    rounds = run_rounds
                elif rounds != run_rounds:
                    raise ValueError("Evaluation rounds differ across paired runs")
                tracker = FirstObservedTargets(targets)
                for row in rows:
                    accuracy = _number(row.get("test_accuracy"), "test_accuracy")
                    if not 0 <= accuracy <= 1:
                        raise ValueError("Accuracies must use fractions [0,1]")
                    augmented = dict(row, group=group["id"], aggregator=group["aggregator"],
                                     attack=group["attack"], method=method, seed=seed)
                    raw_rows.append(augmented)
                    if targets:
                        tracker.observe(dict(row, round=int(row["round"])))
                for name in arrays:
                    values = [_number(row.get(name), name, nullable=name in optional) for row in rows]
                    if name in required and any(value < 0 for value in values):
                        raise ValueError("Negative " + name)
                    method_arrays[name].append(values)
                for record in tracker.records():
                    target_rows.append(dict(group=group["id"], aggregator=group["aggregator"],
                                            attack=group["attack"], method=method, seed=seed,
                                            **record))
                if "targets" in index and index["targets"] != tracker.records():
                    raise ValueError("Saved target records differ from metric observations")
                if index.get("target_file"):
                    target_file = Path(index["target_file"])
                    target_file = (target_file if target_file.is_absolute()
                                   else run_dir / target_file).resolve()
                    try:
                        target_file.relative_to(run_dir.resolve())
                    except ValueError:
                        raise ValueError("target_file must remain within its seed directory")
                    if _json(target_file) != tracker.records():
                        raise ValueError("Target JSON differs from first observed metric crossings")
                    source_hashes[str(target_file)] = _sha(target_file)
                # Optional reader checks, for manifests whose runner records these proofs.
                init = index.get("initialization_sha256")
                if init is not None:
                    if seed in initializations and initializations[seed] != init:
                        raise ValueError("Initialization differs for paired seed " + str(seed))
                    initializations[seed] = init
                partition = index.get("partition_sha256")
                if partition is not None:
                    partitions.add(partition)
            for name in arrays:
                group_arrays[name].append(method_arrays[name])
        for name in arrays:
            arrays[name].append(group_arrays[name])
    if len(partitions) > 1:
        raise ValueError("Different data partitions found across runs")
    arrays = {name: np.asarray(value, dtype=np.float64) for name, value in arrays.items()}
    comm = arrays["communication_B_T_bits"]
    if record_comm_curve or targets:
        if not np.isfinite(comm).all() or np.any(comm < 0) or np.any(np.diff(comm, axis=-1) < 0):
            raise ValueError("Communication observations must be finite, nonnegative and monotonic")
        if not np.all(comm[..., 0] == 0):
            raise ValueError("B_0 must be zero; initialization must be separate")
        n = manifest.get("num_clients", settings.get("n_clients", settings.get(
            "num_clients", settings.get("client_num", settings.get("n", settings.get("clients"))))))
        total = arrays["communication_cumulative_total_bits"]
        if n is not None and (not np.isfinite(total).all()
                              or not np.allclose(comm, total / int(n), rtol=0, atol=1e-8)):
            raise ValueError("B_T differs from cumulative uploaded bits / total n")
    return dict(manifest=manifest, manifest_path=manifest_path, groups=groups, seeds=seeds,
                rounds=np.asarray(rounds, dtype=np.int64), arrays=arrays,
                raw_rows=raw_rows, target_rows=target_rows, targets=targets,
                record_comm_curve=record_comm_curve, source_hashes=source_hashes)


def _read_style(path):
    style = json.loads(json.dumps(DEFAULT_STYLE))
    if path is not None:
        supplied = _json(path)
        style["shade_alpha"] = supplied.get("shade_alpha", style["shade_alpha"])
        for method, changes in supplied.get("methods", {}).items():
            if method not in METHODS:
                raise ValueError("Unknown style method")
            style["methods"][method].update(changes)
    style["shade_alpha"] = float(style["shade_alpha"])
    if not 0 <= style["shade_alpha"] <= 1:
        raise ValueError("shade_alpha must be in [0,1]")
    return style


def _summary_rows(loaded):
    arrays = loaded["arrays"]
    for gi, group in enumerate(loaded["groups"]):
        for vi, method in enumerate(METHODS):
            moments = {}
            for name, data in arrays.items():
                values = data[gi, vi]
                if np.isfinite(values).all():
                    moments[name] = (values.mean(axis=0), values.std(axis=0, ddof=1))
            for ti, round_number in enumerate(loaded["rounds"]):
                row = dict(group=group["id"], aggregator=group["aggregator"],
                           attack=group["attack"], method=method,
                           round=int(round_number), n_seeds=len(loaded["seeds"]))
                for name, (mean, sd) in moments.items():
                    row[name + "_mean"] = mean[ti]
                    row[name + "_sd"] = sd[ti]
                yield row


def _target_summary_rows(loaded):
    records = loaded["target_rows"]
    for group in loaded["groups"]:
        for method in METHODS:
            for target in sorted(float(x) for x in loaded["targets"]):
                selected = [r for r in records if r["group"] == group["id"]
                            and r["method"] == method and r["target_accuracy"] == target]
                reached = [r for r in selected if r["reached"]]
                row = dict(group=group["id"], aggregator=group["aggregator"],
                           attack=group["attack"], method=method, target_accuracy=target,
                           n_seeds=len(selected), reached_seeds=len(reached),
                           reached_fraction=len(reached) / len(selected),
                           summary_condition="conditional_on_reaching_target")
                for name in ("first_observed_round",) + TARGET_METRICS:
                    values = [r[name] for r in reached if r.get(name) is not None]
                    row[name + "_mean_reached_only"] = None if not values else float(np.mean(values))
                    row[name + "_sd_reached_only"] = (None if len(values) < 2 else
                                                       float(np.std(values, ddof=1)))
                yield row


def _save(fig, out, stem):
    for extension in ("pdf", "png"):
        fig.savefig(str(out / (stem + "." + extension)), dpi=300, facecolor="white")
    plt.close(fig)


def _plot_grid(loaded, out, style, metric, communication=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 4, figsize=(13.8, 5.8))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.92, bottom=0.23,
                        wspace=0.30, hspace=0.52)
    data = loaded["arrays"][metric]
    ymean, ysd = data.mean(axis=2), data.std(axis=2, ddof=1)
    xmean = (loaded["arrays"]["communication_B_T_bits"].mean(axis=2) / 1e6
             if communication else None)
    handles = []
    for gi, (ax, group) in enumerate(zip(axes.flat, loaded["groups"])):
        for vi, method in enumerate(METHODS):
            entry = style["methods"][method]
            x = xmean[gi, vi] if communication else loaded["rounds"]
            ax.fill_between(x, ymean[gi, vi] - ysd[gi, vi], ymean[gi, vi] + ysd[gi, vi],
                            color=entry["color"], alpha=style["shade_alpha"], linewidth=0)
            line, = ax.plot(x, ymean[gi, vi], color=entry["color"],
                            linestyle=entry["linestyle"], linewidth=entry["linewidth"],
                            label=entry["label"])
            if gi == 0:
                handles.append(line)
        ax.set_title("{} | {}".format(group["aggregator"], group["attack"]), fontsize=13, pad=3)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)
        if metric == "test_accuracy":
            ax.set_ylim(0, 1)
        if gi % 4 == 0:
            ax.set_ylabel("Test Accuracy" if metric == "test_accuracy" else "CE + L1 penalty")
        if gi >= 4:
            ax.set_xlabel("Mbit/client" if communication else "round")
        if not communication:
            ax.set_xlim(0, int(loaded["rounds"][-1]))
        for text in ax.get_xticklabels() + ax.get_yticklabels():
            text.set_fontweight("bold")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=5, frameon=False, prop={"weight": "bold", "size": 11})
    note = "3 paired seeds; mean +/- one sample SD. No smoothing."
    if communication:
        note += " B_T: mean uplink bits/client at matching rounds; no interpolation."
    fig.text(0.5, 0.012, note, ha="center", fontsize=8, fontweight="bold")
    suffix = "communication" if communication else "round"
    _save(fig, out, "{}_vs_{}".format(metric, suffix))


def export_results(input_path, output_path=None, style_path=None):
    loaded = load_results(input_path)
    out = (Path(output_path).resolve() if output_path is not None
           else loaded["manifest_path"].parent / "figures")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty output directory: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    style = _read_style(style_path)
    raw = loaded["raw_rows"]
    prefix = ["group", "aggregator", "attack", "method", "seed"]
    other_fields = sorted(set().union(*(set(row) for row in raw)).difference(prefix))
    _write_csv(out / "metrics_long.csv", prefix + other_fields, raw)
    summaries = list(_summary_rows(loaded))
    summary_fields = ["group", "aggregator", "attack", "method", "round", "n_seeds"]
    summary_fields += sorted(set().union(*(set(row) for row in summaries)).difference(summary_fields))
    _write_csv(out / "metrics_mean_sd.csv", summary_fields, summaries)
    payload = dict(round=loaded["rounds"], seed=np.asarray(loaded["seeds"], dtype=np.int64),
                   group=np.asarray([g["id"] for g in loaded["groups"]]),
                   method=np.asarray(METHODS))
    payload.update(loaded["arrays"])
    np.savez_compressed(str(out / "curve_arrays.npz"), **payload)
    if loaded["target_rows"]:
        target_fields = prefix + ["target_accuracy", "reached", "right_censored",
                                  "first_observed_round", "observed_test_accuracy",
                                  "previous_evaluation_round", "previous_test_accuracy"]
        target_fields += list(TARGET_METRICS) + ["last_evaluated_round", "last_test_accuracy"]
        _write_csv(out / "targets_by_seed.csv", target_fields, loaded["target_rows"])
        target_summaries = list(_target_summary_rows(loaded))
        fields = ["group", "aggregator", "attack", "method", "target_accuracy",
                  "n_seeds", "reached_seeds", "reached_fraction", "summary_condition"]
        fields += sorted(set().union(*(set(row) for row in target_summaries)).difference(fields))
        _write_csv(out / "targets_summary.csv", fields, target_summaries)
    _plot_grid(loaded, out, style, "test_accuracy")
    _plot_grid(loaded, out, style, "train_objective")
    if loaded["record_comm_curve"]:
        _plot_grid(loaded, out, style, "test_accuracy", communication=True)
    (out / "plot_style.json").write_text(json.dumps(style, indent=2) + "\n", encoding="utf-8")
    for path, digest in loaded["source_hashes"].items():
        if _sha(path) != digest:
            raise ValueError("A source changed during export: " + path)
    provenance = dict(
        schema="cifar10_resnet20_baselines_export_v1",
        input=str(loaded["manifest_path"]), source_sha256=loaded["source_hashes"],
        plot_script_sha256=_sha(Path(__file__).resolve()),
        raw_metric_rows=len(raw), mean_sd_rows=len(summaries),
        target_seed_rows=len(loaded["target_rows"]),
        communication_formula="B_T = sum_{t=1}^T sum_{i in A_t} b_ti / n",
        communication_unit="bits/client", communication_plot_unit="Mbit/client (10^6 bits)",
        initialization_in_B_T=False, downlink_in_B_T=False,
        communication_curve_recorded=loaded["record_comm_curve"],
        communication_curve_alignment="cross-seed means at identical observed rounds",
        sample_sd_ddof=1, interpolation=False, smoothing=False,
        target_summary_condition="reached seeds only; reached count always reported",
        lf_definition="Original uploaded-message proxy; labels unchanged",
        objective_interpretation="Common calibrated CE + L1 evaluation metric; methods retain original update rules",
        output_sha256={p.name: _sha(p) for p in out.iterdir() if p.is_file()})
    (out / "export_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (out / "REDRAW_INSTRUCTIONS.txt").write_text(
        "Copy and edit plot_style.json, then run:\n"
        "python plot_results.py --input PATH_TO_MANIFEST --style edited_style.json --out NEW_DIRECTORY\n"
        "CSV accuracies are fractions [0,1]. Communication is B_T in bits/client.\n"
        "The CE + L1 curve is a common evaluation metric; original baselines retain their original update rules.\n"
        "Communication plots pair identical evaluated rounds and use mean B_T for x;\n"
        "they do not interpolate seeds onto common communication budgets.\n"
        "Thresholds are first OBSERVED crossings; unreached targets remain censored.\n"
        "LF is the original message proxy, with training labels unchanged.\n",
        encoding="utf-8")
    print(json.dumps(dict(output=str(out), raw_rows=len(raw), mean_sd_rows=len(summaries),
                          communication_curve=loaded["record_comm_curve"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Completed manifest.json or its output directory")
    parser.add_argument("--out", type=Path, help="New/empty destination (default: OUTPUT/figures)")
    parser.add_argument("--style", type=Path, help="Edited JSON colours/labels/linestyles")
    args = parser.parse_args()
    export_results(args.input, args.out, args.style)


if __name__ == "__main__":
    main()

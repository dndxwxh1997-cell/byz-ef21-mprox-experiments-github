"""Export and redraw the eight-group CNN component ablation without training.

The grid manifest has a ``groups`` list. Each entry identifies ``id``,
``aggregator`` (RFA/CWTM), ``attack`` (SF/IPM/LF/ALIE), and ``result_file``
(a group-result JSON, relative to the grid manifest or absolute). Optional
``result_sha256`` freezes each source file. Group results retain the existing
``protocol``, ``variants`` and ``final_runs[seed][variant]`` layout.

All evaluated observations are exported, without interpolation or smoothing.
Test accuracy is a fraction in the CSV/NPZ files, and a percentage on plots.
Colours, line styles and labels can be changed with --style, --color,
--linestyle and --label; redraw into a fresh --out directory. No torch import.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
from matplotlib.ticker import MaxNLocator
import numpy as np


ORDER = ("full", "polyak", "subgradient", "no_ef21")
AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF", "ALIE")
ATTACK_IMPLEMENTATIONS = {
    "SF": "original_message_sign_flip", "IPM": "original_message_ipm",
    "LF": "original_message_proxy", "ALIE": "original_message_alie",
}
ATTACK_DISPLAY_LABELS = {"SF": "SF", "IPM": "IPM", "LF": "LF (message proxy)", "ALIE": "ALIE"}
DEFAULT_STYLE = {
    "shade_alpha": 0.15,
    "variants": {
        "full": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.1},
        "polyak": {"color": "#D55E00", "linestyle": "--", "linewidth": 1.8},
        "subgradient": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8},
        "no_ef21": {"color": "#CC79A7", "linestyle": ":", "linewidth": 2.0},
    },
}
PRIORITY_FIELDS = (
    "test_accuracy", "train_objective", "train_ce", "l1_penalty", "l1_norm",
    "test_ce", "exact_zero_fraction", "near_zero_fraction", "elapsed_seconds",
    "update_seconds", "evaluation_seconds", "diagnostic_seconds",
    "compression_relative_error", "compression_delta_sq_sum",
    "compression_error_sq_sum", "message_residual_mse", "tracking_mse",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _schedule(value, last, name):
    if (not isinstance(value, list) or not value
            or any(type(item) is not int for item in value)
            or value != sorted(set(value)) or value[0] != 0 or value[-1] != last):
        raise ValueError(name + " must list increasing integer rounds from 0 through T")
    return value


def _records(run, key, rounds, name):
    records = run.get(key)
    if (not isinstance(records, list) or len(records) != len(rounds)
            or any(not isinstance(row, dict) or type(row.get("round")) is not int
                   or row["round"] != t for row, t in zip(records, rounds))):
        raise ValueError(name + "/" + key + " does not contain every configured observation")
    return records


def _number(value, name, nullable=False):
    if value is None and nullable:
        return np.nan
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(name + " must be finite numeric data")
    return float(value)


def _fields(records):
    """Retain every scalar numeric/null observation, not only fields plotted."""
    names = set()
    for record in records:
        for field, value in record.items():
            if field != "round" and (value is None or type(value) in (int, float)):
                names.add(field)
    return [field for field in PRIORITY_FIELDS if field in names] + sorted(
        names.difference(PRIORITY_FIELDS))


def implementation_metadata(protocol, aggregator, attack):
    """Preserve actual definitions; never relabel true label corruption as LF proxy."""
    aggregation = protocol.get("aggregation_implementation")
    definition = protocol.get("attack_definition")
    old_reference = (protocol.get("experiment") == "nonconvex_cnn_component_ablation_v1"
                     and (aggregator, attack) == ("CWTM", "IPM"))
    if aggregation is None and old_reference:
        aggregation = dict(name="CWTM", function="train_comparison.coordinate_wise_trimmed_mean_torch",
                           trim_each_tail="assumed_byz=f", retained_count="n-2*f", input_weights="equal")
    if definition is None and old_reference:
        definition = dict(name="IPM", implementation="original_message_ipm", strength=0.1,
                          formula="message_i = -0.1 * mean_honest_uploaded_messages")
    if (not isinstance(aggregation, dict) or aggregation.get("name") != aggregator
            or not isinstance(definition, dict) or definition.get("name") != attack):
        raise ValueError("Complete aggregation/attack implementation metadata is required")
    implementation = definition.get("implementation")
    modified = definition.get("labels_are_modified", False)
    if implementation != ATTACK_IMPLEMENTATIONS[attack] or modified is not False:
        raise ValueError("This grid preserves uploaded-message attacks; true label flipping must not be marked as LF proxy")
    return dict(attack_implementation=implementation, labels_are_modified=False,
                aggregation_implementation=json.loads(json.dumps(aggregation)),
                attack_definition=json.loads(json.dumps(definition)))


def load_grid(path):
    """Reject incomplete/unpaired grids and load all raw observations read-only."""
    path = Path(path).resolve()
    grid = _json(path)
    if (not isinstance(grid, dict) or grid.get("schema") != "cnn_ablation_grid_v1"
            or grid.get("status") != "complete"):
        raise ValueError("A completed eight-group manifest is required")
    entries = grid.get("groups")
    if isinstance(entries, dict):
        entries = [dict(entry, id=key) for key, entry in entries.items()]
    if not isinstance(entries, list) or len(entries) != 8:
        raise ValueError("Exactly eight aggregation/attack groups are required")
    groups, labels, coordinates, initialization, identifiers = {}, None, None, {}, set()
    all_metrics, all_probes = [], []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each group must be an object")
        if entry.get("status") != "complete":
            raise ValueError("Every aggregation/attack group must be complete")
        pair = entry.get("aggregator"), entry.get("attack")
        if pair[0] not in AGGREGATORS or pair[1] not in ATTACKS or pair in groups:
            raise ValueError("Unexpected or duplicate aggregation/attack group")
        identifier = entry.get("id", "{}_{}".format(*pair).lower())
        if (not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier)
                or identifier in identifiers):
            raise ValueError("Group ids must be unique safe filename components")
        identifiers.add(identifier)
        source = Path(entry["result_file"])
        source = source.resolve() if source.is_absolute() else (path.parent / source).resolve()
        digest = sha256(source)
        if entry.get("result_sha256") is not None and digest != entry["result_sha256"]:
            raise ValueError(identifier + ": group-result SHA256 mismatch")
        result = _json(source)
        if result.get("status") != "complete":
            raise ValueError(identifier + ": group is incomplete")
        p = result.get("protocol", {})
        if p.get("model") != "cnn" or p.get("aggregator") != pair[0]:
            raise ValueError(identifier + ": CNN model/aggregator metadata differs")
        attack = p.get("attack", "")
        if attack not in (pair[1], "compressed_message_" + pair[1]):
            raise ValueError(identifier + ": attack metadata differs")
        implementations = implementation_metadata(p, *pair)
        seeds, last = p.get("final_seeds"), p.get("final_rounds")
        if (not isinstance(seeds, list) or len(seeds) != 5 or len(set(seeds)) != 5
                or any(type(seed) is not int for seed in seeds)
                or type(last) is not int or last < 1):
            raise ValueError(identifier + ": five distinct seeds and positive T required")
        rounds = _schedule(p.get("evaluation_rounds"), last, "evaluation_rounds")
        probe_rounds = _schedule(p.get("final_diagnostic_rounds"), last,
                                 "final_diagnostic_rounds")
        current = (seeds, rounds, probe_rounds, p.get("final_partition_sha256"))
        if coordinates is None:
            coordinates = current
        elif coordinates != current:
            raise ValueError(identifier + ": seed/round/partition pairing differs across groups")
        display = result.get("variants")
        if (not isinstance(display, dict) or set(display) != set(ORDER)
                or any(not isinstance(value, str) or not value.strip() for value in display.values())
                or len(set(display.values())) != 4):
            raise ValueError(identifier + ": four distinct variant labels required")
        if labels is None:
            labels = display
        elif labels != display:
            raise ValueError(identifier + ": inconsistent variant labels across groups")
        if set(result.get("final_runs", {})) != set(map(str, seeds)):
            raise ValueError(identifier + ": missing or unexpected seeds")
        for seed in seeds:
            runs = result["final_runs"][str(seed)]
            if set(runs) != set(ORDER):
                raise ValueError(identifier + ": missing or unexpected variants")
            for variant in ORDER:
                run = runs[variant]
                name = "{}/{}/{}".format(identifier, seed, variant)
                if run.get("status") != "complete":
                    raise ValueError(name + ": run is incomplete")
                digest0 = run.get("initialization_sha256")
                if not isinstance(digest0, str) or len(digest0) != 64:
                    raise ValueError(name + ": initialization SHA256 is missing")
                if seed in initialization and initialization[seed] != digest0:
                    raise ValueError(name + ": model initialization is not paired")
                initialization[seed] = digest0
                records = _records(run, "metrics", rounds, name)
                probes = _records(run, "grad_diagnostics", probe_rounds, name)
                for record in records:
                    for field in ("train_ce", "l1_penalty", "train_objective", "test_accuracy",
                                  "exact_zero_fraction", "elapsed_seconds"):
                        number = _number(record.get(field), name + "/" + field)
                        if number < 0 or (field in ("test_accuracy", "exact_zero_fraction") and number > 1):
                            raise ValueError(name + "/" + field + ": invalid range")
                    if not np.isclose(record["train_objective"],
                                      record["train_ce"] + record["l1_penalty"],
                                      rtol=1e-12, atol=1e-12):
                        raise ValueError(name + ": objective does not include the saved L1 penalty")
                    all_metrics.append(record)
                all_probes.extend(probes)
        groups[pair] = dict(id=identifier, aggregator=pair[0], attack=pair[1],
                            result=result, result_file=str(source), result_sha256=digest,
                            origin=entry.get("origin", "unspecified"), **implementations)
    return dict(path=path, grid=grid, groups=[groups[(a, b)] for a in AGGREGATORS for b in ATTACKS],
                seeds=coordinates[0], rounds=coordinates[1], probe_rounds=coordinates[2],
                labels=labels, metric_fields=_fields(all_metrics), probe_fields=_fields(all_probes))


def _moments(values):
    values = np.asarray(values, dtype=float)
    present = np.isfinite(values)
    count = present.sum(axis=0)
    mean = np.full(values.shape[1:], np.nan)
    np.divide(np.where(present, values, 0).sum(axis=0), count, out=mean, where=count > 0)
    sd = np.full_like(mean, np.nan)
    centered = np.where(present, values - mean, 0)
    np.divide((centered ** 2).sum(axis=0), count - 1, out=sd, where=count > 1)
    return mean, np.sqrt(sd), count


def _csv_number(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or (type(value) in (int, float) and not np.isfinite(value)):
        return ""
    if type(value) is float:
        return format(value, ".17g")
    return value


def _write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in rows:
            writer.writerow([_csv_number(value) for value in row])


def _arrays(loaded, key, fields):
    arrays = {}
    for field in fields:
        arrays[field] = np.asarray([
            [[[_number(record.get(field), field, nullable=True) for record in
                group["result"]["final_runs"][str(seed)][variant][key]]
              for seed in loaded["seeds"]] for variant in ORDER]
            for group in loaded["groups"]], dtype=np.float64)
    return arrays


def export_observations(loaded, destination):
    metrics = _arrays(loaded, "metrics", loaded["metric_fields"])
    probes = _arrays(loaded, "grad_diagnostics", loaded["probe_fields"])
    common = ["group", "aggregator", "attack"]
    for stem, fields, arrays, rounds in (
            ("metrics", loaded["metric_fields"], metrics, loaded["rounds"]),
            ("diagnostics", loaded["probe_fields"], probes, loaded["probe_rounds"])):
        def long_rows():
            for gi, group in enumerate(loaded["groups"]):
                for vi, variant in enumerate(ORDER):
                    for si, seed in enumerate(loaded["seeds"]):
                        for ti, t in enumerate(rounds):
                            yield [group["id"], group["aggregator"], group["attack"],
                                   group["attack_implementation"], "false"] + [seed, variant, t] + [
                                arrays[field][gi, vi, si, ti] for field in fields]
        def summary_rows():
            for gi, group in enumerate(loaded["groups"]):
                for vi, variant in enumerate(ORDER):
                    moments = {field: _moments(arrays[field][gi, vi]) for field in fields}
                    for ti, t in enumerate(rounds):
                        yield [group["id"], group["aggregator"], group["attack"]] + [variant, t] + [
                            value[ti] for field in fields for value in moments[field]]
        _write_csv(destination / (stem + "_long.csv"),
                   common + ["attack_implementation", "labels_are_modified", "seed", "variant",
                             "communication_round"] + fields, long_rows())
        _write_csv(destination / (stem + "_mean_sd.csv"),
                   common + ["variant", "communication_round"] + [
                       field + suffix for field in fields for suffix in ("_mean", "_sd", "_n")],
                   summary_rows())
    payload = dict(group=np.asarray([g["id"] for g in loaded["groups"]]),
                   aggregator=np.asarray([g["aggregator"] for g in loaded["groups"]]),
                   attack=np.asarray([g["attack"] for g in loaded["groups"]]),
                   variant=np.asarray(ORDER), seed=np.asarray(loaded["seeds"], dtype=np.int64),
                   communication_round=np.asarray(loaded["rounds"], dtype=np.int64),
                   diagnostic_round=np.asarray(loaded["probe_rounds"], dtype=np.int64))
    payload.update({"metrics__" + field: values for field, values in metrics.items()})
    payload.update({"diagnostics__" + field: values for field, values in probes.items()})
    with (destination / "curve_arrays.npz").open("xb") as stream:
        np.savez_compressed(stream, **payload)
    return metrics, probes


def read_style(path=None, colors=(), linestyles=(), labels=(), shade_alpha=None):
    style = json.loads(json.dumps(DEFAULT_STYLE))
    if path is not None:
        custom = _json(Path(path))
        if set(custom).difference(("shade_alpha", "variants")):
            raise ValueError("Style JSON supports only shade_alpha and variants")
        style["shade_alpha"] = custom.get("shade_alpha", style["shade_alpha"])
        for variant, values in custom.get("variants", {}).items():
            if variant not in ORDER or not isinstance(values, dict):
                raise ValueError("Unexpected style variant")
            style["variants"][variant].update(values)
    for pairs, field in ((colors, "color"), (linestyles, "linestyle"), (labels, "label")):
        for pair in pairs:
            variant, separator, value = pair.partition("=")
            if not separator or variant not in ORDER or not value:
                raise ValueError("Style overrides require VARIANT=VALUE")
            style["variants"][variant][field] = value
    if shade_alpha is not None:
        style["shade_alpha"] = shade_alpha
    alpha = _number(style["shade_alpha"], "shade_alpha")
    if not 0 <= alpha <= 1:
        raise ValueError("shade_alpha must be in [0,1]")
    for variant, values in style["variants"].items():
        if set(values).difference(("color", "linestyle", "linewidth", "label")):
            raise ValueError("Unexpected style property for " + variant)
        if (not is_color_like(values["color"]) or values["linestyle"] not in
                ("-", "--", "-.", ":", "solid", "dashed", "dashdot", "dotted")):
            raise ValueError("Invalid colour/line style for " + variant)
        if _number(values["linewidth"], "linewidth") <= 0:
            raise ValueError("linewidth must be positive")
        if "label" in values and (not isinstance(values["label"], str) or not values["label"].strip()):
            raise ValueError("Display label must be nonempty")
    return style


def _panel(ax, x, values, labels, style, ylabel, fraction=False):
    handles = []
    for vi, variant in enumerate(ORDER):
        mean, sd, _ = _moments(values[vi])
        scale = 100.0 if fraction else 1.0
        options = dict(style["variants"][variant])
        label = options.pop("label", labels[variant])
        line, = ax.plot(x, mean * scale, label=label, **options)
        ax.fill_between(x, (mean - sd) * scale, (mean + sd) * scale,
                        color=options["color"], alpha=style["shade_alpha"], linewidth=0)
        handles.append(line)
    ax.set_xlabel("Communication round")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, x[-1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.5)
    return handles


def _save(fig, destination, stem):
    for suffix in (".pdf", ".png"):
        fig.savefig(str(destination / (stem + suffix)), dpi=220,
                    metadata={"Title": "Nonconvex CNN component ablation"})
    plt.close(fig)


def plot_figures(loaded, destination, metrics, style):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    labels, rounds = loaded["labels"], loaded["rounds"]
    footer = "Five paired seeds: {}. Mean +/- one sample SD (ddof=1). No smoothing.".format(
        ", ".join(map(str, loaded["seeds"])))
    for gi, group in enumerate(loaded["groups"]):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
        for ax, field, title, ylabel, fraction in (
                (axes[0], "train_objective", "(a) Common regularized training objective",
                 "Cross-entropy + L1 penalty", False),
                (axes[1], "test_accuracy", "(b) Test accuracy", "Test accuracy (%)", True)):
            handles = _panel(ax, rounds, metrics[field][gi], labels, style, ylabel, fraction)
            ax.set_title(title, fontsize=10.5)
        fig.suptitle("Nonconvex L1-regularized CNN ablation: {} / {}".format(
            group["aggregator"], ATTACK_DISPLAY_LABELS[group["attack"]]), y=0.99, fontsize=12)
        fig.legend(handles, [line.get_label() for line in handles], loc="upper center",
                   bbox_to_anchor=(0.5, 0.944), ncol=2, frameon=False, fontsize=9)
        fig.text(0.5, 0.015, footer, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.045, 1, 0.84))
        _save(fig, destination, group["id"] + "_performance")
    for field, stem, ylabel, fraction in (
            ("test_accuracy", "cnn_ablation_grid_accuracy", "Test accuracy (%)", True),
            ("train_objective", "cnn_ablation_grid_objective", "Cross-entropy + L1 penalty", False)):
        fig, axes = plt.subplots(2, 4, figsize=(16.8, 7.4), sharex=True)
        for gi, (group, ax) in enumerate(zip(loaded["groups"], axes.flat)):
            handles = _panel(ax, rounds, metrics[field][gi], labels, style, ylabel, fraction)
            ax.set_title("{} / {}".format(group["aggregator"], ATTACK_DISPLAY_LABELS[group["attack"]]), fontsize=11)
        fig.suptitle("Nonconvex L1-regularized CNN component ablation", y=0.99, fontsize=13)
        fig.legend(handles, [line.get_label() for line in handles], loc="upper center",
                   bbox_to_anchor=(0.5, 0.953), ncol=4, frameon=False, fontsize=10)
        fig.text(0.5, 0.012, footer, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.045, 1, 0.89))
        _save(fig, destination, stem)


def export_grid(input_path, out_dir=None, style=None):
    loaded = load_grid(input_path)
    destination = Path(out_dir).resolve() if out_dir else loaded["path"].parent / "figures_and_exports"
    # Every redraw is a new artifact set; never touch the source logs or old figures.
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Refusing to use nonempty output directory: " + str(destination))
    for group in loaded["groups"]:
        if destination == Path(group["result_file"]).parent:
            raise ValueError("Output must be separate from every group-result directory")
    destination.mkdir(parents=True, exist_ok=True)
    style = read_style() if style is None else style
    metrics, _ = export_observations(loaded, destination)
    plot_figures(loaded, destination, metrics, style)
    with (destination / "plot_style.json").open("x", encoding="utf-8") as stream:
        json.dump(style, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    provenance = dict(grid_manifest=str(loaded["path"]), grid_manifest_sha256=sha256(loaded["path"]),
                      plot_script_sha256=sha256(Path(__file__).resolve()),
                      attack_display_labels=ATTACK_DISPLAY_LABELS,
                      groups=[{k: g[k] for k in ("id", "aggregator", "attack", "origin", "result_file",
                                               "result_sha256", "attack_implementation", "labels_are_modified",
                                               "aggregation_implementation", "attack_definition")}
                              for g in loaded["groups"]],
                      variant_order=list(ORDER), seeds=loaded["seeds"],
                      evaluation_rounds=loaded["rounds"], diagnostic_rounds=loaded["probe_rounds"],
                      metric_fields=loaded["metric_fields"], diagnostic_fields=loaded["probe_fields"],
                      accuracy_unit="fraction in CSV/NPZ; percent in figures", standard_deviation_ddof=1,
                      interpolation="none", smoothing="none", npz_axis_order="group, variant, seed, round")
    with (destination / "export_provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    with (destination / "REDRAW_INSTRUCTIONS.txt").open("x", encoding="utf-8") as stream:
        stream.write("All CSV/NPZ observations are raw evaluated values; accuracy uses fractions [0,1].\n"
                     "Long CSVs retain attack_implementation and labels_are_modified=false: LF is the original message proxy.\n"
                     "communication_round is the original integer round. Missing optional observations are blank/NaN.\n"
                     "No unmeasured rounds were invented or interpolated. Mean/SD tables use sample SD (ddof=1).\n"
                     "NPZ metric arrays have axes: group, variant, seed, evaluation round. Diagnostic arrays\n"
                     "use the diagnostic_round coordinate instead. Load with numpy.load(..., allow_pickle=False).\n"
                     "To change colours/lines/labels, copy and edit plot_style.json, then run:\n"
                     'python plot_cnn_ablation_grid.py --input "{}" --style "edited_style.json" --out "NEW_EMPTY_DIRECTORY"\n'
                     "CLI overrides are also available: --color full=#0072B2 --linestyle polyak=--\n"
                     "Source result JSONs contain all individual metric records and raw-log/checkpoint paths.\n".format(loaded["path"]))
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--style", type=Path, help="JSON with shade_alpha and per-variant styles")
    parser.add_argument("--color", action="append", default=[], metavar="VARIANT=COLOR")
    parser.add_argument("--linestyle", action="append", default=[], metavar="VARIANT=STYLE")
    parser.add_argument("--label", action="append", default=[], metavar="VARIANT=LABEL")
    parser.add_argument("--shade-alpha", type=float)
    args = parser.parse_args(argv)
    try:
        style = read_style(args.style, args.color, args.linestyle, args.label, args.shade_alpha)
        destination = export_grid(args.input, args.out, style)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, "Export/plot failed: {}\n".format(error))
    print("Saved figures and lossless observations: " + str(destination))
    return destination


if __name__ == "__main__":
    main()

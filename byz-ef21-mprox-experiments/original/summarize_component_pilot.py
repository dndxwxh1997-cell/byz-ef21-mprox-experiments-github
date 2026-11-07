"""Audit a completed pilot/final experiment and export transparent summaries.

This offline script never imports torch, changes training sources, or ranks
lambda/ratio sensitivity settings against different regularized objectives.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from plot_component_pilot import STYLES, _completed_statistics


PARAMETERS = ("gamma", "beta", "prox_lam", "compress_ratio")
SELECTION_PURPOSE = "shared_gamma_beta_selection"
PURPOSES = (SELECTION_PURPOSE, "lambda_sensitivity_only", "compression_sensitivity_only")


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError("{} must be a finite number.".format(label))
    if value < 0 or (positive and value == 0):
        raise ValueError("{} must be {}.".format(label, "positive" if positive else "nonnegative"))
    return float(value)


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("{} must be an integer >= {}.".format(label, minimum))
    return value


def _close(left, right):
    return bool(np.isclose(left, right, rtol=1e-12, atol=1e-12))


def _same_setting(actual, expected, label):
    if not isinstance(actual, dict) or actual.get("id") != expected["id"]:
        raise ValueError("{} setting does not match its configured candidate.".format(label))
    for name in PARAMETERS:
        if not _close(_number(actual.get(name), label + "/" + name), expected[name]):
            raise ValueError("{} differs from the configured {}.".format(label, name))


def _audit(data):
    if not isinstance(data, dict) or data.get("status") != "complete":
        raise ValueError("The experiment is not complete; no summary or manuscript claims will be written.")
    protocol, variants, _, _, _ = _completed_statistics(data)
    candidates = protocol.get("pilot_candidates")
    if not isinstance(candidates, list) or len(candidates) != 10:
        raise ValueError("This protocol requires exactly ten pilot configurations.")
    pilot_rounds = _integer(protocol.get("pilot_rounds"), "protocol/pilot_rounds")
    pilot_seed = _integer(protocol.get("pilot_seed"), "protocol/pilot_seed", 0)
    if protocol.get("pilot_budget_rounds_per_variant") != 10 * pilot_rounds:
        raise ValueError("Pilot budget must equal ten configurations times pilot_rounds for each variant.")
    if protocol.get("lambda_and_ratio_sensitivity_not_used_for_selection") is not True:
        raise ValueError("Lambda/ratio sensitivity must be explicitly excluded from shared selection.")
    selection = data.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("The completed experiment is missing its shared-parameter selection.")
    tail = _integer(selection.get("tail_rounds"), "selection/tail_rounds")
    if tail > pilot_rounds:
        raise ValueError("Selection tail must exclude initialization and fit within pilot rounds.")
    groups = data.get("pilot_runs")
    if not isinstance(groups, dict):
        raise ValueError("The result JSON is missing raw pilot runs.")
    reported_rows = selection.get("candidates")
    if not isinstance(reported_rows, list) or len(reported_rows) != 10:
        raise ValueError("Selection must record all ten candidate configurations.")
    reported = {}
    for row in reported_rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in reported:
            raise ValueError("Selection candidate IDs must be distinct strings.")
        reported[row["id"]] = row

    rows = []
    ids = set()
    for order, candidate in enumerate(candidates):
        if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), str):
            raise ValueError("Each pilot candidate needs a string ID.")
        candidate_id = candidate["id"]
        if candidate_id in ids or candidate_id not in reported:
            raise ValueError("Pilot candidate IDs must be unique and match the saved selection.")
        ids.add(candidate_id)
        if candidate.get("purpose") not in PURPOSES:
            raise ValueError("Unknown candidate purpose: {}.".format(candidate.get("purpose")))
        values = {name: _number(candidate.get(name), candidate_id + "/" + name, positive=True)
                  for name in PARAMETERS}
        if values["beta"] > 1 or values["compress_ratio"] > 1:
            raise ValueError("Momentum beta and compression ratio must not exceed one.")
        group = groups.get(candidate_id)
        if not isinstance(group, dict) or set(group) != set(STYLES):
            raise ValueError("{} must contain all four pilot variants.".format(candidate_id))
        eligible = candidate["purpose"] == SELECTION_PURPOSE
        saved = reported[candidate_id]
        if saved.get("eligible_for_selection") is not eligible or saved.get("all_variants_complete") is not True:
            raise ValueError("Saved selection eligibility/completeness is inconsistent for {}.".format(candidate_id))
        if saved.get("tie_break_order") != order:
            raise ValueError("Saved candidate tie-breaking order is inconsistent.")
        row = dict(candidate_id=candidate_id, purpose=candidate["purpose"], eligible_for_selection=eligible,
                   shared_selection_rank="", selected_shared=False, **values)
        row.update(pilot_seed=pilot_seed, pilot_rounds_per_run=pilot_rounds,
                   complete_variant_runs=len(STYLES), total_communication_rounds=pilot_rounds * len(STYLES),
                   tail_rounds=tail, total_wall_seconds=0.0)
        scores = []
        for variant in STYLES:
            run = group[variant]
            label = "pilot_runs/{}/{}".format(candidate_id, variant)
            if not isinstance(run, dict) or run.get("status") != "complete" or run.get("seed") != pilot_seed:
                raise ValueError("{} is not a complete run of the single configured pilot seed.".format(label))
            _same_setting(run.get("setting"), candidate, label)
            metrics = run.get("metrics")
            if not isinstance(metrics, list) or len(metrics) != pilot_rounds + 1:
                raise ValueError("{} must contain initialization plus all pilot rounds.".format(label))
            for round_id, record in enumerate(metrics):
                if not isinstance(record, dict) or record.get("round") != round_id:
                    raise ValueError("{} metrics must follow rounds 0..pilot_rounds exactly.".format(label))
                _number(record.get("validation_ce"), label + "/validation_ce")
            score = sum(item["validation_ce"] for item in metrics[-tail:]) / tail
            saved_scores = saved.get("validation_tail_ce_by_variant", {})
            if not _close(score, _number(saved_scores.get(variant), candidate_id + "/saved_score")):
                raise ValueError("Raw validation CE does not reproduce the saved score for {}.".format(label))
            row[variant + "_tail_validation_ce"] = score
            zero_fraction = _number(metrics[-1].get("exact_zero_fraction"), label + "/exact_zero_fraction")
            if zero_fraction > 1:
                raise ValueError("Exact-zero fractions must be in [0, 1].")
            row[variant + "_final_exact_zero_fraction"] = zero_fraction
            ratio = metrics[-1].get("compression_relative_error")
            row[variant + "_final_compression_relative_error"] = (
                "" if ratio is None else _number(ratio, label + "/compression_relative_error"))
            timing = run.get("timing")
            if not isinstance(timing, dict):
                raise ValueError("{} is missing timing information.".format(label))
            row["total_wall_seconds"] += _number(timing.get("total_seconds"), label + "/total_seconds")
            scores.append(score)
        row["equal_variant_mean_tail_validation_ce"] = sum(scores) / len(scores)
        if not _close(row["equal_variant_mean_tail_validation_ce"],
                      _number(saved.get("mean_validation_tail_ce"), candidate_id + "/saved_mean_score")):
            raise ValueError("Raw pilot data do not reproduce the equal-variant selection score.")
        rows.append(row)

    purpose_counts = {purpose: sum(row["purpose"] == purpose for row in rows) for purpose in PURPOSES}
    if tuple(purpose_counts[purpose] for purpose in PURPOSES) != (6, 2, 2):
        raise ValueError("Expected six shared-selection, two lambda, and two ratio configurations.")
    eligible_rows = sorted((row for row in rows if row["eligible_for_selection"]),
                           key=lambda row: (row["equal_variant_mean_tail_validation_ce"],
                                            next(i for i, item in enumerate(rows) if item is row)))
    for rank, row in enumerate(eligible_rows, 1):
        row["shared_selection_rank"] = rank
    winner = eligible_rows[0]
    winner["selected_shared"] = True
    selected = selection.get("selected_setting")
    _same_setting(selected, dict(id=winner["candidate_id"], **{name: winner[name] for name in PARAMETERS}),
                  "selection/selected_setting")
    for seed in protocol["final_seeds"]:
        for variant in STYLES:
            _same_setting(data["final_runs"][str(seed)][variant].get("setting"), selected,
                          "final_runs/{}/{}".format(seed, variant))
    return protocol, variants, rows, winner, tail


def _sweep(rows, purpose, varying):
    members = [row for row in rows if row["purpose"] == purpose]
    fixed = [name for name in PARAMETERS if name != varying]
    if not members or any(not all(_close(row[name], members[0][name]) for name in fixed) for row in members):
        raise ValueError("Sensitivity configurations must vary only {}.".format(varying))
    baseline = [row for row in rows if row["eligible_for_selection"]
                and all(_close(row[name], members[0][name]) for name in fixed)]
    if len(baseline) != 1:
        raise ValueError("Each sensitivity sweep needs exactly one matching baseline candidate.")
    sweep = sorted(baseline + members, key=lambda row: row[varying])
    if len({row[varying] for row in sweep}) != len(sweep):
        raise ValueError("Sensitivity x-values must be distinct.")
    return sweep


def _sensitivity_figure(protocol, labels, rows, tail, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    try:
        handles = []
        definitions = (
            ("lambda_sensitivity_only", "prox_lam", "(a) L1 coefficient sensitivity", r"L1 coefficient $\lambda$"),
            ("compression_sensitivity_only", "compress_ratio", "(b) Compression sensitivity", "Retained-coordinate ratio"),
        )
        for panel, (purpose, parameter, title, xlabel) in enumerate(definitions):
            sweep = _sweep(rows, purpose, parameter)
            x = [row[parameter] for row in sweep]
            ax = axes[panel]
            for variant, style in STYLES.items():
                line, = ax.plot(x, [row[variant + "_tail_validation_ce"] for row in sweep],
                                marker="o", markersize=4, label=labels[variant], **style)
                if panel == 0:
                    handles.append(line)
            ax.set_xscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels([format(value, ".4g") for value in x])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel("Tail-averaged validation cross-entropy", fontsize=10)
            extra = ("ratio={}".format(format(sweep[0]["compress_ratio"], ".4g"))
                     if parameter == "prox_lam" else "lambda={}".format(format(sweep[0]["prox_lam"], ".4g")))
            fixed_label = "Fixed gamma={}, beta={}, {}".format(
                format(sweep[0]["gamma"], ".4g"), format(sweep[0]["beta"], ".4g"), extra)
            ax.set_title(title + "\n" + fixed_label, fontsize=10, pad=8)
            ax.grid(alpha=0.25, linewidth=0.5)
            ax.tick_params(labelsize=9)
        prefix = "SMOKE TEST: " if protocol.get("smoke", False) else ""
        fig.suptitle(prefix + "Pilot sensitivity: one seed ({}), no seed-SD bands".format(
            protocol["pilot_seed"]), fontsize=12, y=0.99)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075),
                   ncol=4, frameon=False, fontsize=9)
        caption = ("Validation CE is averaged over the last {} pilot rounds; other parameters stay fixed within each panel.\n"
                   "Lambda and compression sweeps are sensitivity checks only and are excluded from shared-parameter selection.").format(tail)
        fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, 0.22, 1, 0.93), w_pad=2.0)
        paths = []
        for extension in ("pdf", "png"):
            path = destination / ("component_pilot_sensitivity." + extension)
            fig.savefig(str(path), dpi=300, bbox_inches="tight")
            paths.append(str(path))
        return paths
    finally:
        plt.close(fig)


def _tex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in str(value))


def _latex(protocol, winner, tail, partition_seed, validation_disjoint):
    pilot_sizes = protocol["pilot_samples_per_client"]
    final_sizes = protocol["final_samples_per_client"]
    template = r"""% Generated from completed raw pilot/final runs; methodological text, no superiority claim.
@SMOKE@
\paragraph{Experimental setup.}
We use MNIST with a linear softmax classifier, CWTM aggregation, and IPM
attacks of strength $@ATTACK@$. There are $n=@N@$ clients, including
$f=@F@$ Byzantine clients. The training pool contains $@POOL@$ examples,
and the test set contains $@TEST@$ examples. One fixed IID allocation
@PARTITION@ assigns $@FINAL_SIZES@$ examples per client by independent
uniform sampling without replacement within each client; cross-client
overlap is allowed. The final objective is the honest-client empirical mean
plus $\lambda\|x\|_1$, retaining overlapping sample occurrences and including
both weights and biases in $x$.

\paragraph{Shared-parameter pilot.}
Every variant receives the same ten configurations and $@PILOT_ROUNDS@$
communication rounds per configuration ($@BUDGET@$ rounds per variant),
using one pilot seed, $@PILOT_SEED@$. A common validation set of
$@VALIDATION@$ examples (seed $@VALIDATION_SEED@$) is @WITHHELD@
Pilot client sizes range from $@PILOT_MIN@$ to $@PILOT_MAX@$.
Among six learning-rate/momentum candidates, we minimize the equally
weighted mean across the four variants of validation cross-entropy
averaged over the last $@TAIL@$ pilot rounds. Ties follow the prespecified
candidate order. Two additional L1-coefficient settings and two compression
settings are sensitivity checks only: they do not participate in selection,
and regularized training objectives are not ranked across different
$\lambda$. The selected common setting is $\gamma=@GAMMA@$, $\beta=@BETA@$,
$\lambda=@LAMBDA@$, and retained-coordinate ratio $@RATIO@$
(candidate \texttt{@WINNER@}).

\paragraph{Final comparison and diagnostics.}
We freeze this configuration and restore the original client allocations
from the complete training pool, reinstating their withheld validation occurrences.
The four variants use $@FINAL_ROUNDS@$ communication rounds, batch size
$@BATCH@$, and five paired training seeds $\{@SEEDS@\}$. They share the
allocation and, within each seed, initialization and minibatch sequences.
Full MPROX is compared with variants that replace STORM with normalized
Polyak momentum, the L1 proximal step with an explicit subgradient step,
or Top-$k$ with unscaled contractive random-$k$ compression.
Gradient MSE uses full local cross-entropy gradients and excludes L1;
the proximal-gradient mapping uses fixed step $@MAPPING_STEP@$.

% Caption for component_pilot_performance.pdf
\caption{Component ablation after selecting one common configuration by
the pilot. Left: the honest-client empirical objective including L1 on
weights and biases. Right: test accuracy. Lines show means and bands show
one sample standard deviation ($\mathrm{ddof}=1$) across five paired seeds
($@SEED_RANGE@$). Round $0$ is initialization; the curves use chronological
iterates, not a randomly selected output iterate.}

% Caption for component_pilot_mechanisms.pdf
\caption{Mechanism diagnostics for the same five-seed final comparison:
exact-zero parameter fractions, gradient-estimator MSE, pooled compression
error ratios, and EF21 tracking MSE. Gradient diagnostics exclude L1;
sparsity and regularization include biases. Compression ratios are
$\sum_{i\in\mathcal H}\|c_i-\delta_i\|^2/
\sum_{i\in\mathcal H}\|\delta_i\|^2$ within each round;
zero-denominator cases are omitted. Lines and bands show means and one
sample standard deviation over available seeds.}

% Caption for component_pilot_sensitivity.pdf
\caption{Single-seed pilot sensitivity to the L1 coefficient (left) and
retained-coordinate ratio (right), with other parameters fixed within
each panel. Values are validation cross-entropy averaged over the last
$@TAIL@$ pilot rounds using seed $@PILOT_SEED@$; no across-seed uncertainty
bands are available. These sensitivity settings are excluded from shared
parameter selection and are not ranked by regularized training objective.}
"""
    seeds = protocol["final_seeds"]
    final_size_label = (str(final_sizes[0]) if len(set(final_sizes)) == 1
                        else "{}\\text{{--}}{}".format(min(final_sizes), max(final_sizes)))
    values = {
        "SMOKE": (r"\textbf{SMOKE TEST: reduced data and rounds; functional validation only.}"
                  if protocol.get("smoke", False) else ""),
        "ATTACK": protocol["attack_strength"], "N": protocol["clients"], "F": protocol["attack_num"],
        "POOL": protocol["training_pool_size"], "TEST": protocol["test_size"],
        "PARTITION": ("(partition seed ${}$)".format(partition_seed) if partition_seed is not None else ""),
        "FINAL_SIZES": final_size_label, "PILOT_ROUNDS": protocol["pilot_rounds"],
        "BUDGET": protocol["pilot_budget_rounds_per_variant"], "PILOT_SEED": protocol["pilot_seed"],
        "VALIDATION": protocol["validation_size"], "VALIDATION_SEED": protocol["validation_seed"],
        "WITHHELD": ("excluded from all pilot client datasets."
                     if validation_disjoint else "specified by the saved pilot data split."),
        "PILOT_MIN": min(pilot_sizes), "PILOT_MAX": max(pilot_sizes), "TAIL": tail,
        "GAMMA": format(winner["gamma"], ".12g"), "BETA": format(winner["beta"], ".12g"),
        "LAMBDA": format(winner["prox_lam"], ".12g"), "RATIO": format(winner["compress_ratio"], ".12g"),
        "WINNER": _tex_escape(winner["candidate_id"]), "FINAL_ROUNDS": protocol["final_rounds"],
        "BATCH": protocol["batch_size"], "SEEDS": ",".join(map(str, seeds)),
        "SEED_RANGE": ", ".join(map(str, seeds)), "MAPPING_STEP": protocol["mapping_step"],
    }
    for key, value in values.items():
        template = template.replace("@" + key + "@", str(value))
    return template


def _partition_evidence(source_path, protocol):
    partition_seed = None
    validation_disjoint = False
    partition = source_path.parent / "final_client_partition.json"
    if partition.exists():
        allocation = json.loads(partition.read_text(encoding="utf-8"))
        canonical = json.dumps(allocation, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != protocol.get("final_partition_sha256"):
            raise ValueError("Saved final partition does not match protocol SHA256.")
        partition_seed = allocation.get("specification", {}).get("partition_seed")
    split_path = source_path.parent / "pilot_data_split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        canonical = json.dumps(split, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != protocol.get("pilot_split_sha256"):
            raise ValueError("Saved pilot split does not match protocol SHA256.")
        validation = set(split["validation_indices"])
        clients = split["pilot_client_indices"]
        validation_disjoint = all(validation.isdisjoint(indices) for indices in clients)
        if not validation_disjoint or len(validation) != protocol["validation_size"]:
            raise ValueError("Validation examples must be excluded from every pilot client.")
    return partition_seed, validation_disjoint


def summarize_results(path, out_dir=None):
    """Audit all 60 completed runs, then export CSV, sensitivity plots, and prose."""
    source_path = Path(path).resolve()
    with source_path.open("r", encoding="utf-8") as source:
        data = json.load(source)
    protocol, labels, rows, winner, tail = _audit(data)
    # Prevalidate both sensitivity families and supporting artifacts before writes.
    _sweep(rows, "lambda_sensitivity_only", "prox_lam")
    _sweep(rows, "compression_sensitivity_only", "compress_ratio")
    for name in ("pilot_samples_per_client", "final_samples_per_client"):
        sizes = protocol.get(name)
        if not isinstance(sizes, list) or len(sizes) != protocol.get("clients"):
            raise ValueError("protocol/{} must list one dataset size per client.".format(name))
        for size in sizes:
            _integer(size, "protocol/" + name)
    if protocol.get("final_refits_validation") is not True or protocol.get("L1_includes_bias") is not True:
        raise ValueError("Final-refit and bias-regularization metadata do not match this protocol.")
    partition_seed, validation_disjoint = _partition_evidence(source_path, protocol)
    destination = Path(out_dir).resolve() if out_dir is not None else source_path.parent
    if destination != source_path.parent and source_path.parent not in destination.parents:
        raise ValueError("Summary output must stay inside the new input result directory.")
    latex = _latex(protocol, winner, tail, partition_seed, validation_disjoint)
    destination.mkdir(parents=True, exist_ok=True)

    table_path = destination / "pilot_selection_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paths = [str(table_path)]
    paths.extend(_sensitivity_figure(protocol, labels, rows, tail, destination))
    tex_path = destination / "component_pilot_setup_captions.tex"
    tex_path.write_text(latex, encoding="utf-8")
    paths.append(str(tex_path))

    banner = "SMOKE TEST: functional validation only; not paper results.\n\n" if protocol.get("smoke", False) else ""
    runtime = data.get("runtime", {})
    text = banner + "Shared-parameter component ablation: audited summary\n\n"
    text += "Source: {}\n".format(source_path)
    text += "Completion: all 40 pilot runs and 20 final runs validated.\n"
    text += "Pilot: one seed {}; 10 configurations x 4 variants x {} communication rounds.\n".format(
        protocol["pilot_seed"], protocol["pilot_rounds"])
    text += "Each variant receives {} pilot rounds; this equalizes rounds, not gradient evaluations or wall time.\n".format(
        protocol["pilot_budget_rounds_per_variant"])
    text += "Only six gamma/beta candidates are ranked; lambda and ratio rows are sensitivity-only.\n"
    text += "Selection: equal-variant mean of the last {} pilot validation-CE values; ties use candidate order.\n".format(tail)
    text += "Selected ID: {}; gamma={}, beta={}, lambda={}, retained ratio={}.\n".format(
        winner["candidate_id"], winner["gamma"], winner["beta"], winner["prox_lam"], winner["compress_ratio"])
    text += "No selection uses comparisons of regularized training objectives across lambda values.\n"
    text += "Validation size={}, seed={}; disjointness checked from saved indices: {}.\n".format(
        protocol["validation_size"], protocol["validation_seed"], validation_disjoint)
    text += "Pilot samples/client: {}..{}; final samples/client: {}..{}. Final restores the saved client allocation from the full pool.\n".format(
        min(protocol["pilot_samples_per_client"]), max(protocol["pilot_samples_per_client"]),
        min(protocol["final_samples_per_client"]), max(protocol["final_samples_per_client"]))
    text += "Final seeds: {}; T={}; final lines/bands use mean +/- sample SD (ddof=1).\n".format(
        protocol["final_seeds"], protocol["final_rounds"])
    text += "Sensitivity figure uses one pilot seed and has no across-seed SD, confidence intervals, or p-values.\n"
    text += "Objective: honest-client empirical mean plus L1, retaining overlap occurrences and including biases.\n"
    text += "Gradient MSE excludes L1; mapping step={}; near-zero threshold={}.\n".format(
        protocol["mapping_step"], protocol["near_zero_threshold"])
    text += "Runtime recorded by training: device={}, GPU={}, Python={}, PyTorch={}.\n".format(
        runtime.get("device", "unavailable"), runtime.get("device_name", "unavailable"),
        runtime.get("python", "unavailable"), runtime.get("torch", "unavailable"))
    text += "This report describes protocol and selection; it does not assert statistical significance or superiority.\n"
    text += "\nFiles:\n" + "\n".join(Path(item).name for item in paths) + "\n"
    readme_path = destination / "README_component_pilot.txt"
    readme_path.write_text(text, encoding="utf-8")
    paths.append(str(readme_path))
    return paths


def main():
    parser = argparse.ArgumentParser(description="Audit and summarize a completed 40-pilot/20-final experiment.")
    parser.add_argument("--input", required=True, help="Completed component_pilot_results.json.")
    parser.add_argument("--out", default=None, help="Optional subdirectory inside the input result directory.")
    args = parser.parse_args()
    try:
        paths = summarize_results(args.input, out_dir=args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, "Summary refused: {}\n".format(error))
    for path in paths:
        print("Saved: " + path)


if __name__ == "__main__":
    main()

"""Read-only verification of the eight fixed-parameter CNN ablation groups.

--group RESULT_JSON checks one newly trained group and creates its report.
--input GRID_JSON checks all eight certified groups, verifies immutable raw
artifacts (including the existing CWTM/IPM group), and creates grid summaries.
No training or plotting module is imported; checkpoints are loaded on CPU.
"""

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from verify_cnn_component_ablation import (
    CNNComponentVerifier, EXPERIMENT as OLD_EXPERIMENT, PARAMETER_COUNT,
    SHARED_VALUES, VARIANTS, SEEDS,
)
from verify_component_original_main import expected_original_config
from verify_component_pilot import SUMMARY_METRICS, finite, mean_sd, read_json, sha256


SOURCE = Path(__file__).resolve().parent
SCHEMA = "cnn_ablation_grid_v1"
GROUP_EXPERIMENT = "nonconvex_cnn_ablation_grid_group_v1"
ATTACKS = {"SF": "sign_flip", "IPM": "ipm", "LF": "label_flip", "ALIE": "alie"}
AGGREGATORS = {"RFA": "rfa", "CWTM": "cwtm"}
GROUP_IDS = tuple("{}_{}".format(a.lower(), b.lower()) for a in AGGREGATORS for b in ATTACKS)
ARTIFACT_KEYS = (
    "csv_log", "text_log", "round_log", "compression_client_log", "gradient_log",
    "final_checkpoint", "sampled_output_checkpoint",
)
GROUP_OUTPUTS = ("validation_report.json", "verified_final_endpoints.csv", "final_summary.csv", "paired_final_summary.csv")
GRID_OUTPUTS = ("grid_validation_report.json", "grid_verified_final_endpoints.csv", "grid_final_summary.csv", "grid_paired_final_summary.csv")
PAIR_KEYS = (
    "train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy", "test_ce",
    "exact_zero_count", "near_zero_count", "parameter_count", "l2_norm",
)
IMMUTABLE_PROTOCOL_KEYS = (
    "dataset", "model", "objective_class", "model_dimension", "input_shape", "preprocessing",
    "clients", "attack_num", "batch_size", "training_pool_size", "test_size", "shared_setting",
    "tune_budget", "tuning_budget_per_variant", "momentum_convention", "momentum_formula",
    "polyak_history_weight", "polyak_fresh_gradient_weight", "no_ef21_protocol",
    "final_seeds", "final_rounds", "evaluate_every", "evaluation_rounds", "diagnostic_every",
    "final_diagnostic_rounds", "partition_seed", "final_partition_sha256", "final_samples_per_client",
    "L1_includes_bias", "honest_initialization_all_clients", "mapping_step", "near_zero_threshold",
    "eval_batch_size", "data_file_sha256",
)


def group_identity(protocol):
    aggregator = protocol.get("aggregator")
    attack = protocol.get("attack_name", protocol.get("attack", "").replace("compressed_message_", ""))
    if aggregator not in AGGREGATORS or attack not in ATTACKS:
        raise ValueError("Unsupported aggregation/attack identity: {!r}/{!r}".format(aggregator, attack))
    return aggregator, attack


def dependency_hashes():
    return {name: sha256(SOURCE / name) for name in (
        "verify_cnn_component_ablation.py", "verify_component_pilot.py", "verify_component_original_main.py",
    )}


def safe_artifact(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Artifact escapes its result directory: " + str(relative))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run_artifacts(results, result_path):
    root = Path(result_path).resolve().parent
    mapping = {}
    for seed in SEEDS:
        group = results["final_runs"][str(seed)]
        for variant in VARIANTS:
            run = group[variant]
            for key in ARTIFACT_KEYS:
                path = safe_artifact(root, run[key])
                if str(path) in mapping:
                    raise ValueError("Two run artifacts share a file: " + str(path))
                mapping[str(path)] = sha256(path)
    if len(mapping) != 140:
        raise ValueError("Each complete group must have 140 distinct raw log/model files")
    return mapping


class GridGroupVerifier(CNNComponentVerifier):
    """Reuse the original CNN artifact checks, replacing only grid identities."""

    def verify_hashes(self):
        frozen = self.results.get("source_hashes", {})
        protected = self.results.get("protected_files", {})
        self.check(bool(frozen), "Missing frozen training source manifest", "frozen_sources")
        self.check(bool(protected), "Missing protected-original manifest", "protected_original_files")
        self.check(all(Path(name).is_absolute() for name in frozen), "Frozen sources must be absolute", "frozen_sources")
        self.check(all(Path(name).is_absolute() for name in protected), "Protected originals must be absolute", "protected_original_files")
        self.hash_map(frozen, "frozen_sources")
        for required in ("train_cnn_component_ablation.py", "noef21_ablation.py", "sgdm_polyak_ablation.py", "component_ablation.py", "cnn.py"):
            self.check(any(Path(name).name == required for name in frozen),
                       "Required original implementation absent: " + required, "frozen_sources")
        self.check(any("grid" in Path(name).stem and "train" in Path(name).stem for name in frozen),
                   "New grid runner absent from frozen sources", "frozen_sources")
        for relative, expected in self.protocol.get("source_sha256", {}).items():
            self.check(frozen.get(str((SOURCE / relative).resolve())) == expected,
                       "Protocol/frozen source hash differs: " + relative, "frozen_sources")
        sidecar = self.out / "protected_original_files.json"
        if sidecar.exists():
            self.check(read_json(sidecar) == protected, "Protected-original sidecar differs", "protected_original_files")
        # Shared old artifacts are hashed once by --input, after all groups
        # finish. Per-group reports explicitly defer this shared-only check.
        self.evidence["protected_original_files"] = dict(file_count=len(protected), shared_content_hashes_deferred_to_grid=True)
        data = self.protocol.get("data_file_sha256", {})
        self.check(bool(data), "Missing raw MNIST hash manifest", "dataset_hashes")
        self.hash_map(data, "dataset_hashes", Path(self.protocol["data_root"]))

    def verify_protocol_and_split(self):
        actual = self.protocol
        aggregator, attack = group_identity(actual)
        self.check(actual.get("experiment") == GROUP_EXPERIMENT, "Incorrect grid-group experiment", "protocol")
        self.check(actual.get("attack_name") == attack and actual.get("attack") == "compressed_message_" + attack,
                   "Attack label/identifier differs", "protocol")
        expected_config = expected_original_config(actual["batch_size"], actual["attack_num"])
        expected_config.update(robust_agg=AGGREGATORS[aggregator], attack_type=ATTACKS[attack])
        self.check(actual.get("original_main_config") == expected_config,
                   "Original main configuration changed beyond aggregator/attack", "protocol")
        if attack == "IPM":
            self.close(actual.get("attack_strength"), 0.1, "Original IPM strength", "protocol")
        if attack == "LF":
            semantics = actual.get("lf_semantics", actual.get("attack_implementation", "original_message_proxy"))
            self.check(semantics == "original_message_proxy" or
                       (isinstance(semantics, dict) and semantics.get("LF") == "original_message_proxy"),
                       "LF changed from the original upload-message proxy", "protocol")
        runtime = self.results.get("runtime", {})
        history_cpu = runtime.get("history_cpu", actual.get("history_cpu"))
        self.check(history_cpu is True, "New runtime must disclose CPU-only output-history storage", "runtime")
        normalized = copy.deepcopy(actual)
        normalized.update(experiment=OLD_EXPERIMENT, aggregator="CWTM", attack="compressed_message_IPM", attack_strength=0.1,
                          original_main_config=expected_original_config(actual["batch_size"], actual["attack_num"]))
        self.protocol = normalized
        try:
            super().verify_protocol_and_split()
        finally:
            self.protocol = actual
        self.evidence["grid_group"] = dict(aggregator=aggregator, attack=attack,
                                           original_aggregation_and_attack_implementation=True, history_cpu=True)

    def compare_text_log(self, run, metrics, phase, rounds, label):
        aggregator, attack = group_identity(self.protocol)
        with self.path(run["text_log"]).open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            self.check(header.get("phase") == phase and header.get("seed") == run["seed"] and header.get("rounds") == rounds,
                       label + ": log header identity differs", "text_log")
            config = header["config"]
            for key in SHARED_VALUES:
                self.close(config.get(key), run["setting"][key], label + ": config/" + key, "pairing")
            self.check(config.get("variant") == run["variant"] and config.get("batch_size") == self.protocol["batch_size"],
                       label + ": variant/batch differs", "pairing")
            self.check(config.get("data_seed") == run["seed"] and
                       config.get("compression_seed") == 1000000 + run["seed"] * self.protocol["clients"],
                       label + ": paired RNG configuration differs", "pairing")
            self.check(config.get("attack_type") == ATTACKS[attack] and config.get("attack_num") == self.protocol["attack_num"] and
                       config.get("robust_agg") == AGGREGATORS[aggregator] and config.get("prox_type") == "l1" and
                       config.get("assumed_byz") == self.protocol["attack_num"],
                       label + ": attack/aggregation/prox differs", "pairing")
            self.check(config.get("compress_method", "topk") == "topk", label + ": Top-k changed", "pairing")
            for expected in metrics:
                line = next(stream, None)
                self.check(line is not None and json.loads(line) == expected,
                           label + ": metric JSON line differs/round=" + str(expected["round"]), "text_log")
                self.counts["metric_json_lines"] += 1
            trailer = json.loads(next(stream))
            self.check(trailer.get("status") == "complete" and trailer.get("timing") == run["timing"] and
                       trailer.get("final_parameter_sha256") == run["final_parameter_sha256"],
                       label + ": completion trailer differs", "text_log")
            self.check(not any(line.strip() for line in stream), label + ": extra text log records", "text_log")

    def verify_gradients(self, run, metrics, rounds, phase, label):
        super().verify_gradients(run, metrics, rounds, phase, label)
        for row in run["grad_diagnostics"]:
            if "message_residual_mse" in row:
                self.close(row["message_residual_mse"], row["tracking_mse"], label + ": gradient message-residual alias", "gradient_diagnostics")
        for row in metrics.values():
            if "message_residual_mse" in row:
                self.close(row["message_residual_mse"], row["tracking_mse"], label + ": metric message-residual alias", "gradient_diagnostics")


def rows_from_values(results, values, aggregator, attack):
    endpoints, summaries, paired = [], [], []
    for variant in VARIANTS:
        for seed in SEEDS:
            endpoints.append(dict(aggregator=aggregator, attack=attack, seed=seed, variant=variant,
                                  **{key: values[variant][seed].get(key) for key in SUMMARY_METRICS}))
        row = dict(aggregator=aggregator, attack=attack, variant=variant, label=results["variants"][variant], model="cnn",
                   n_seeds=5, seeds="42;43;44;45;46", tuning_budget=0,
                   standard_deviation="sample SD, ddof=1", **SHARED_VALUES)
        for key in SUMMARY_METRICS:
            mean, sd, n = mean_sd([values[variant][seed].get(key) for seed in SEEDS])
            row.update({key + "_mean": mean, key + "_sd": sd, key + "_n": n})
        summaries.append(row)
        if variant != "full":
            row = dict(aggregator=aggregator, attack=attack, variant=variant, reference="full", n_pairs=5,
                       difference_definition="variant_minus_full", standard_deviation="sample SD of paired differences, ddof=1")
            for key in SUMMARY_METRICS:
                differences = [values[variant][seed][key] - values["full"][seed][key] for seed in SEEDS
                               if finite(values[variant][seed].get(key)) and finite(values["full"][seed].get(key))]
                mean, sd, n = mean_sd(differences)
                row.update({key + "_mean_difference": mean, key + "_sd_difference": sd, key + "_n": n})
            paired.append(row)
    return endpoints, summaries, paired


def final_values_from_results(results):
    values = {variant: {} for variant in VARIANTS}
    for seed in SEEDS:
        for variant in VARIANTS:
            run = results["final_runs"][str(seed)][variant]
            last = run["metrics"][-1]
            entry = {key: last.get(key) for key in SUMMARY_METRICS}
            entry.update({key: run["grad_diagnostics"][-1][key] for key in
                          ("estimator_mse", "tracking_mse", "prox_gradient_mapping_sq", "true_grad_mean_norm")})
            entry.update(run["timing"])
            entry.update(compress_ratio=run["setting"]["compress_ratio"], compression_k=run["compressor"]["k"],
                         contraction_alpha=run["compressor"]["contraction_alpha"])
            values[variant][seed] = entry
    return values


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_group(path, output=None):
    started = time.perf_counter()
    verifier = GridGroupVerifier(path)
    out = Path(output).resolve() if output else verifier.out
    out.mkdir(parents=True, exist_ok=True)
    collisions = [name for name in GROUP_OUTPUTS if (out / name).exists()]
    if collisions:
        raise FileExistsError("Verification never overwrites outputs: " + ", ".join(collisions))
    artifacts = {}
    try:
        verifier.verify()
        artifacts = run_artifacts(verifier.results, path)
    except Exception as error:
        verifier.check(False, "Group verification exception: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    aggregator, attack = group_identity(verifier.protocol)
    if passed:
        for name, rows in zip(GROUP_OUTPUTS[1:], rows_from_values(verifier.results, verifier.final_values, aggregator, attack)):
            write_csv(out / name, rows)
    report = dict(
        schema="cnn_ablation_grid_group_validation_v1", status="passed" if passed else "failed",
        smoke=verifier.smoke, experiment=GROUP_EXPERIMENT, aggregator=aggregator, attack=attack,
        generated_at_utc=datetime.now(timezone.utc).isoformat(), input=str(verifier.input), input_sha256=sha256(verifier.input),
        verifier_sha256=sha256(Path(__file__)), verifier_dependency_sha256=dependency_hashes(),
        elapsed_seconds=time.perf_counter() - started, total_checks=sum(verifier.checks.values()),
        checks_by_category=dict(verifier.checks), failure_count=verifier.failure_count, failures=verifier.failures,
        warnings=verifier.warnings, counts=dict(verifier.counts), evidence=verifier.evidence,
        artifact_sha256=artifacts, summary_files=list(GROUP_OUTPUTS[1:]) if passed else [],
        limitations=["Shared protected-original contents are hashed once by the final grid verifier.",
                     "Intermediate state vectors were not saved; recorded aggregates and final checkpoint norms are verified.",
                     "No-EF21 residuals concern direct TopK(v); other variants compress v-g."],
    )
    with (out / GROUP_OUTPUTS[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report, out / GROUP_OUTPUTS[0]


class GridVerifier:
    def __init__(self, path):
        self.input = Path(path).resolve()
        self.out = self.input.parent
        self.results = read_json(path)
        self.checks, self.counts = Counter(), Counter()
        self.failures, self.failure_count = [], 0
        self.evidence, self.rows = {}, ([], [], [])
        self._hashes = {}

    def check(self, condition, label, category="grid"):
        self.checks[category] += 1
        if not condition:
            self.failure_count += 1
            if len(self.failures) < 200:
                self.failures.append(label)
        return bool(condition)

    def digest(self, path):
        path = Path(path).resolve()
        if path not in self._hashes:
            self._hashes[path] = sha256(path)
        return self._hashes[path]

    def hash_map(self, mapping, category):
        for name, expected in mapping.items():
            path = Path(name)
            self.check(path.is_absolute() and path.is_file() and self.digest(path) == expected,
                       "Changed or missing {}: {}".format(category, name), category)

    def reused_group(self, entry, result_path, results):
        root = result_path.parent
        report_path = Path(entry.get("report_file", root / "validation_report.json"))
        bundle_path = Path(entry.get("bundle_manifest_file", root / "bundle_manifest.json"))
        report = read_json(report_path)
        smoke = results["protocol"].get("smoke") is True
        self.check(results["protocol"].get("experiment") == OLD_EXPERIMENT and results.get("status") == "complete",
                   "Reused group must be the completed original CNN experiment", "reuse")
        self.check(report.get("status") == "passed" and report.get("failure_count") == 0 and
                   report.get("input_sha256") == self.digest(result_path), "Old strict report does not certify current old results", "reuse")
        self.check(report.get("verifier_sha256") == self.digest(SOURCE / "verify_cnn_component_ablation.py"),
                   "Original verifier source changed", "reuse")
        raw = run_artifacts(results, result_path)
        if smoke:
            # The earlier three-round functional check intentionally has no
            # publication bundle. Recheck its original reader in memory only;
            # never write another report in its old result directory.
            old_verifier = CNNComponentVerifier(result_path)
            old_verifier.verify()
            self.check(old_verifier.failure_count == 0,
                       "Original smoke reader failed: " + repr(old_verifier.failures), "reuse")
            self.checks.update({"reused_smoke_" + name: count for name, count in old_verifier.checks.items()})
            self.evidence["reused_smoke_fresh_read"] = dict(
                total_checks=sum(old_verifier.checks.values()), failure_count=old_verifier.failure_count,
                raw_artifact_sha256=raw, report_written=False)
        else:
            bundle = read_json(bundle_path)
            self.check(bundle.get("result_sha256") == self.digest(result_path) and
                       bundle.get("validation_report_sha256") == self.digest(report_path), "Old bundle/report provenance differs", "reuse")
            listing = bundle.get("files", {})
            for name, expected in raw.items():
                relative = Path(name).relative_to(root).as_posix()
                record = listing.get(relative, {})
                self.check(record.get("sha256") == expected and record.get("size_bytes") == Path(name).stat().st_size,
                           "Old raw log/model differs from its bundle manifest: " + relative, "reuse_artifact_hashes")
        self.check(report.get("counts", {}).get("final_runs") == 20 and
                   report.get("counts", {}).get("final_xT_checkpoints") == 20, "Old report did not traverse all twenty runs", "reuse")
        self.hash_map(results.get("source_hashes", {}), "reused_frozen_sources")
        self.hash_map(results.get("protected_files", {}), "reused_protected_originals")
        self.counts["reused_verified_runs"] += 20
        self.counts["reused_raw_artifacts"] += len(raw)
        self.evidence[entry["id"]] = dict(origin="reused_verified", result_file=str(result_path),
                                           report_file=str(report_path), report_sha256=self.digest(report_path),
                                           bundle_manifest_file=None if smoke else str(bundle_path),
                                           bundle_manifest_sha256=None if smoke else self.digest(bundle_path),
                                           raw_artifact_count=len(raw))

    def new_group(self, entry, result_path, results):
        report_path = Path(entry.get("report_file", result_path.parent / "validation_report.json"))
        report = read_json(report_path)
        self.check(report.get("schema") == "cnn_ablation_grid_group_validation_v1" and report.get("status") == "passed" and
                   report.get("failure_count") == 0, "New group lacks a passing strict report: " + entry["id"], "group_report")
        self.check(report.get("input_sha256") == self.digest(result_path) and
                   Path(report.get("input", "")).resolve() == result_path, "Group report certifies a different result: " + entry["id"], "group_report")
        self.check(report.get("verifier_sha256") == self.digest(Path(__file__)) and
                   report.get("verifier_dependency_sha256") == dependency_hashes(), "Group verifier/dependency source drift: " + entry["id"], "group_report")
        self.check(report.get("aggregator") == entry["aggregator"] and report.get("attack") == entry["attack"],
                   "Group report identity differs: " + entry["id"], "group_report")
        self.check(report.get("counts", {}).get("final_runs") == 20 and
                   report.get("counts", {}).get("final_xT_checkpoints") == 20, "Group report did not traverse all twenty runs", "group_report")
        expected_artifacts = {}
        for seed in SEEDS:
            for variant in VARIANTS:
                run = results["final_runs"][str(seed)][variant]
                self.check(run.get("origin") == "new_training", "New group contains a reused run", "group_report")
                for key in ARTIFACT_KEYS:
                    path = safe_artifact(result_path.parent, run[key])
                    expected_artifacts[str(path)] = self.digest(path)
        self.check(len(expected_artifacts) == 140 and report.get("artifact_sha256") == expected_artifacts,
                   "Group raw artifacts no longer match its strict report: " + entry["id"], "group_artifact_hashes")
        self.hash_map(results.get("source_hashes", {}), "new_frozen_sources")
        self.counts["new_training_runs"] += 20
        self.counts["new_raw_artifacts"] += len(expected_artifacts)
        self.evidence[entry["id"]] = dict(origin="new_training", result_file=str(result_path),
                                           report_file=str(report_path), report_sha256=self.digest(report_path),
                                           raw_artifact_count=len(expected_artifacts))

    def verify(self):
        grid = self.results
        self.check(grid.get("schema") == SCHEMA and grid.get("status") == "complete", "Grid is incomplete or has wrong schema")
        entries = grid.get("groups", [])
        self.check(len(entries) == 8 and {entry.get("id") for entry in entries} == set(GROUP_IDS),
                   "Grid must contain the eight distinct requested aggregation/attack groups")
        protected = grid.get("protected_files", {})
        self.check(bool(protected), "Grid has no protected-original map", "protected_originals")
        self.hash_map(protected, "protected_originals")
        loaded = {}
        for entry in entries:
            try:
                aggregator, attack = entry["aggregator"], entry["attack"]
                self.check(aggregator in AGGREGATORS and attack in ATTACKS and
                           entry["id"] == "{}_{}".format(aggregator.lower(), attack.lower()), "Grid entry identity differs")
                result_path = Path(entry["result_file"]).resolve()
                self.check(Path(entry["result_file"]).is_absolute() and entry.get("status") == "complete" and
                           self.digest(result_path) == entry.get("result_sha256"), "Grid entry is incomplete or result SHA differs")
                result = read_json(result_path)
                self.check(result.get("status") == "complete" and group_identity(result["protocol"]) == (aggregator, attack),
                           "Actual group identity differs: " + entry["id"])
                if entry.get("origin") == "reused_verified":
                    self.check(entry["id"] == "cwtm_ipm", "Only CWTM/IPM may reuse the old group", "reuse")
                    self.reused_group(entry, result_path, result)
                else:
                    self.check(entry.get("origin") == "new_training" and entry["id"] != "cwtm_ipm",
                               "Expected exactly seven newly trained groups", "group_report")
                    self.new_group(entry, result_path, result)
                    self.check(result.get("protected_files") == protected,
                               "Group protected-original map differs from the shared grid map: " + entry["id"],
                               "protected_originals")
                loaded[entry["id"]] = (result_path, result)
                values = final_values_from_results(result)
                for destination, rows in zip(self.rows, rows_from_values(result, values, aggregator, attack)):
                    destination.extend(rows)
                self.counts["groups"] += 1
            except Exception as error:
                self.check(False, "Group {} verification exception: {!r}".format(entry.get("id"), error), "exception")
        if "cwtm_ipm" in loaded:
            reference_path, reference = loaded["cwtm_ipm"]
            reference_protocol = reference["protocol"]
            partition_sha = self.digest(safe_artifact(reference_path.parent, reference_protocol["partition_file"]))
            for group_id, (path, result) in loaded.items():
                p = result["protocol"]
                for key in IMMUTABLE_PROTOCOL_KEYS:
                    self.check(p.get(key) == reference_protocol.get(key),
                               "Parameter/data/schedule changed in {}/{}".format(group_id, key), "cross_group_pairing")
                self.check(self.digest(safe_artifact(path.parent, p["partition_file"])) == partition_sha,
                           "Partition is not a byte-for-byte original copy: " + group_id, "cross_group_pairing")
                for seed in SEEDS:
                    reference_run = reference["final_runs"][str(seed)]["full"]
                    for variant in VARIANTS:
                        run = result["final_runs"][str(seed)][variant]
                        self.check(run["initialization_sha256"] == reference_run["initialization_sha256"],
                                   "Model initialization unpaired across groups", "cross_group_pairing")
                        for key in PAIR_KEYS:
                            self.check(run["metrics"][0][key] == reference_run["metrics"][0][key],
                                       "Initial metric unpaired across groups/" + key, "cross_group_pairing")
                        for key in ("estimator_mse", "true_grad_mean_norm", "true_grad_mean_sq"):
                            self.check(run["grad_diagnostics"][0].get(key) == reference_run["grad_diagnostics"][0].get(key),
                                       "Initial gradient estimator unpaired across groups/" + key, "cross_group_pairing")
                data_root = Path(p["data_root"])
                self.hash_map({str((data_root / name).resolve()): expected for name, expected in p["data_file_sha256"].items()}, "dataset_hashes")
            declared_protocol = grid.get("protocol", {})
            for key in ("shared_setting", "final_seeds", "final_rounds"):
                self.check(declared_protocol.get(key) == reference_protocol.get(key), "Grid shared protocol differs/" + key)
        self.check(self.counts["groups"] == 8 and self.counts["new_training_runs"] == 140 and
                   self.counts["reused_verified_runs"] == 20, "Expected 8 groups / 140 new / 20 verified reused runs")
        self.check([len(rows) for rows in self.rows] == [160, 32, 24], "Grid summary row counts differ")


def verify_grid(path, output=None):
    started = time.perf_counter()
    verifier = GridVerifier(path)
    out = Path(output).resolve() if output else verifier.out
    out.mkdir(parents=True, exist_ok=True)
    collisions = [name for name in GRID_OUTPUTS if (out / name).exists()]
    if collisions:
        raise FileExistsError("Verification never overwrites outputs: " + ", ".join(collisions))
    try:
        verifier.verify()
    except Exception as error:
        verifier.check(False, "Grid verification exception: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    if passed:
        for name, rows in zip(GRID_OUTPUTS[1:], verifier.rows):
            write_csv(out / name, rows)
    report = dict(
        schema="cnn_ablation_grid_validation_v1", status="passed" if passed else "failed",
        smoke=verifier.results.get("protocol", {}).get("smoke") is True,
        generated_at_utc=datetime.now(timezone.utc).isoformat(), input=str(verifier.input), input_sha256=sha256(verifier.input),
        verifier_sha256=sha256(Path(__file__)), verifier_dependency_sha256=dependency_hashes(),
        elapsed_seconds=time.perf_counter() - started, total_checks=sum(verifier.checks.values()),
        checks_by_category=dict(verifier.checks), failure_count=verifier.failure_count, failures=verifier.failures,
        counts=dict(verifier.counts), evidence=verifier.evidence,
        summary_files=list(GRID_OUTPUTS[1:]) if passed else [],
    )
    with (out / GRID_OUTPUTS[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report, out / GRID_OUTPUTS[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--group", type=Path, help="Completed newly trained group result JSON")
    mode.add_argument("--input", type=Path, help="Completed eight-group grid manifest JSON")
    parser.add_argument("--out", type=Path, help="Fresh optional directory for verification outputs")
    args = parser.parse_args(argv)
    try:
        report, path = verify_group(args.group, args.out) if args.group else verify_grid(args.input, args.out)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(dict(status=report["status"], checks=report["total_checks"], failures=report["failure_count"],
                          counts=report["counts"], report=str(path)), ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

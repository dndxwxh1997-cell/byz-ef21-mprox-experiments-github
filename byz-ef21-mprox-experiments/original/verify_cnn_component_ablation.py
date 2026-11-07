"""Read-only verification of the five-seed nonconvex CNN component experiment.

Checks saved raw observations, composite objectives, paired initialization and
final xT checkpoints. It never trains or imports a training/plotting module.
Verification outputs are created exclusively and never overwrite older files.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from verify_component_pilot import (
    Verifier, SEEDS, SUMMARY_METRICS, finite, mean_sd, payload_digest,
    read_json, sha256,
)
from verify_component_original_main import FIXED_SETTING, expected_original_config


SOURCE = Path(__file__).resolve().parent
EXPERIMENT = "nonconvex_cnn_component_ablation_v1"
VARIANTS = ("full", "polyak", "subgradient", "no_ef21")
PARAMETER_COUNT = 268362
SHARED_VALUES = dict(gamma=0.01, beta=0.1, prox_lam=1e-4, compress_ratio=0.1)
OUTPUT_NAMES = (
    "validation_report.json", "verified_final_endpoints.csv",
    "final_summary.csv", "paired_final_summary.csv",
)


def schedule(rounds, every):
    return sorted(set([0, rounds] + list(range(every, rounds + 1, every))))


class CNNComponentVerifier(Verifier):
    def __init__(self, input_path):
        super().__init__(input_path)
        self.final_values = {variant: {} for variant in VARIANTS}

    def verify_hashes(self):
        protected = self.results.get("protected_files", {})
        frozen = self.results.get("source_hashes", {})
        self.check(bool(protected), "Protected originals map is empty", "protected_original_files")
        self.check(bool(frozen), "Frozen source map is empty", "frozen_sources")
        for mapping, category in ((protected, "protected_original_files"), (frozen, "frozen_sources")):
            self.check(all(Path(path).is_absolute() for path in mapping), category + ": paths must be absolute", category)
            self.hash_map(mapping, category)
        self.check(any(Path(path).name == "train_cnn_component_ablation.py" for path in frozen),
                   "CNN runner missing from frozen sources", "frozen_sources")
        for required in ("noef21_ablation.py", "sgdm_polyak_ablation.py", "component_ablation.py", "cnn.py"):
            self.check(any(Path(path).name == required for path in frozen),
                       "Component/CNN implementation missing from frozen sources: " + required, "frozen_sources")
        sidecar = self.out / "protected_original_files.json"
        self.check(sidecar.is_file() and read_json(sidecar) == protected,
                   "Protected-original sidecar differs or is missing", "protected_original_files")
        for name, expected in self.protocol.get("source_sha256", {}).items():
            self.check(frozen.get(str((SOURCE / name).resolve())) == expected,
                       "Protocol/frozen source mismatch: " + name, "frozen_sources")
        data = self.protocol.get("data_file_sha256", {})
        self.check(bool(data), "Raw MNIST hash manifest missing", "dataset_hashes")
        self.hash_map(data, "dataset_hashes", Path(self.protocol["data_root"]))

    def verify_protocol_and_split(self):
        p = self.protocol
        self.check(self.results.get("status") == "complete", "Experiment incomplete", "protocol")
        self.check(p.get("experiment") == EXPERIMENT, "Incorrect experiment identity", "protocol")
        self.check(set(self.results.get("variants", {})) == set(VARIANTS), "Incorrect four variants", "protocol")
        setting = p["shared_setting"]
        self.check(setting == FIXED_SETTING, "Fixed source-derived setting identity differs", "protocol")
        for key, value in SHARED_VALUES.items():
            self.close(setting.get(key), value, "Shared original-main setting/" + key, "protocol")
        self.check(p.get("tune_budget") == p.get("tuning_budget_per_variant") == 0,
                   "Tuning budget must be zero", "protocol")
        self.check(not self.results.get("pilot_runs") and "selection" not in self.results,
                   "Unexpected tuning/selection", "protocol")
        self.check(p.get("final_seeds") == list(SEEDS), "Incorrect five paired seeds", "protocol")
        self.check(p.get("dataset", "").lower() == "mnist" and p.get("model") == "cnn"
                   and p.get("aggregator") == "CWTM", "Incorrect CNN task/aggregator", "protocol")
        self.check(p.get("attack") == "compressed_message_IPM", "Incorrect upload-message IPM attack", "protocol")
        self.close(p.get("attack_strength"), 0.1, "IPM strength", "protocol")
        self.check(p.get("honest_initialization_all_clients") is True,
                   "All-client honest initialization policy differs", "protocol")
        self.check(p.get("L1_includes_bias") is True, "L1 must include biases", "protocol")
        self.close(p.get("mapping_step"), 0.01, "Mapping step", "protocol")
        self.close(p.get("near_zero_threshold"), 1e-5, "Near-zero threshold", "protocol")
        if self.smoke:
            expected = dict(clients=4, attack_num=1, batch_size=10, training_pool_size=256,
                            test_size=128, final_rounds=3, diagnostic_every=1)
        else:
            expected = dict(clients=20, attack_num=9, batch_size=10, training_pool_size=10000,
                            test_size=1000, final_rounds=1000, diagnostic_every=100)
        for name, wanted in expected.items():
            self.check(p.get(name) == wanted, "Fixed CNN protocol/" + name + " differs", "protocol")
        self.check(p.get("original_main_config") == expected_original_config(p["batch_size"], p["attack_num"]),
                   "Recorded original main configuration differs", "protocol")
        self.check(p.get("momentum_convention") == "original_sgdm_history_beta"
                   and p.get("momentum_formula") == "v_new = beta * v_old + (1 - beta) * grad_next",
                   "Polyak must use the original SGDM beta convention", "protocol")
        self.close(p.get("polyak_history_weight"), 0.1, "Polyak history weight", "protocol")
        self.close(p.get("polyak_fresh_gradient_weight"), 0.9, "Polyak fresh-gradient weight", "protocol")
        no_ef21 = p.get("no_ef21_protocol", {})
        self.check(no_ef21.get("ef21_enabled") is False and no_ef21.get("compression_input") == "v_new"
                   and no_ef21.get("server_message_update") == "server_g_vec = attacked_c_i; overwrite, never accumulate",
                   "No-EF21 must directly compress STORM and overwrite received messages", "protocol")
        rounds = p["final_rounds"]
        self.check(p.get("final_diagnostic_rounds") == schedule(rounds, p["diagnostic_every"]),
                   "Gradient diagnostic schedule differs", "protocol")
        self.check(p.get("evaluation_rounds") == schedule(rounds, 1 if self.smoke else 10),
                   "Full evaluation schedule differs", "protocol")
        self.check(p.get("partition_seed") == 42, "Partition seed differs", "split")
        self.check(p.get("historical_partition_recovered", False) is False
                   and p.get("historical_hyperparameters_recorded", False) is False,
                   "Do not claim unrecorded historical partition/source recovery", "protocol")
        partition = read_json(self.path(p["partition_file"]))
        self.check(payload_digest(partition) == p["final_partition_sha256"], "Partition hash differs", "split")
        indices = partition["client_indices"]
        size = p["training_pool_size"] // p["clients"]
        self.check(len(indices) == p["clients"], "Partition client count differs", "split")
        self.check(p["final_samples_per_client"] == [size] * p["clients"], "Declared allocation sizes differ", "split")
        for i, samples in enumerate(indices):
            self.check(len(samples) == len(set(samples)) == size,
                       "Per-client uniform subset size differs/client={}".format(i), "split")
            self.check(all(isinstance(j, int) and 0 <= j < p["training_pool_size"] for j in samples),
                       "Invalid client sample index", "split")
        self.final_indices = indices
        if "reference_task_file" in p:
            reference = read_json(Path(p["reference_task_file"]))["config"]
            self.check(reference == p["reference_task_config"], "Original task reference changed", "protocol")
            if not self.smoke:
                for original, new in (("dataset", "dataset"), ("model", "model"), ("clients", "clients"),
                                      ("attack_num", "attack_num"), ("batch_size", "batch_size"),
                                      ("data_ceil", "training_pool_size"), ("test_ceil", "test_size"),
                                      ("epochs", "final_rounds")):
                    self.check(str(reference[original]).lower() == str(p[new]).lower(),
                               "Saved original CNN task differs/" + original, "protocol")
        self.evidence["fixed_nonconvex_protocol"] = dict(
            model="CNN", composite_objective="honest-client mean CE + lambda * L1(all parameters)",
            shared_setting=setting, tuning_budget=0, seeds=list(SEEDS),
            evaluation_rounds=p["evaluation_rounds"], diagnostic_rounds=p["final_diagnostic_rounds"],
            historical_partition_recovered=False,
        )

    def round_rows(self, run, label):
        key = next((name for name in ("round_log", "round_timing_log", "round_csv_log") if name in run), None)
        if key is None:
            raise ValueError("No every-round timing/compression CSV in run")
        with self.path(run[key]).open(newline="", encoding="utf-8") as stream:
            raw_rows = list(csv.DictReader(stream))
        rows = []
        for raw in raw_rows:
            row = {key: None if value == "" else float(value) for key, value in raw.items()}
            for key, value in row.items():
                self.check(value is None or finite(value), label + ": nonfinite round observation/" + key, "round_csv")
            self.check(int(row["round"]) == row["round"], label + ": nonintegral round", "round_csv")
            rows.append(row)
        expected = list(range(1, self.protocol["final_rounds"] + 1))
        actual = [int(row["round"]) for row in rows]
        self.check(actual in (expected, [0] + expected), label + ": incomplete/duplicate round CSV", "round_csv")
        self.counts["round_csv_rows"] += len(rows)
        return {int(row["round"]): row for row in rows}

    def verify_compression(self, run, metrics, rounds, label, round_rows):
        first = self.protocol["attack_num"]
        count = self.protocol["clients"] - first
        dimension = int(metrics[0]["parameter_count"])
        k = max(1, int(dimension * run["setting"]["compress_ratio"]))
        with self.path(run["compression_client_log"]).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for t in range(1, rounds + 1):
                delta_sum = error_sum = tracking_sum = drift_sum = correction_sum = 0.0
                for i in range(first, first + count):
                    raw = next(reader, None)
                    if not self.check(raw is not None, label + ": truncated compression CSV", "compression"):
                        return
                    row = {key: None if value == "" else float(value) for key, value in raw.items()
                           if key not in ("ef21_enabled", "compression_input_kind")}
                    if run["variant"] == "no_ef21":
                        self.check(raw.get("ef21_enabled") == "False"
                                   and raw.get("compression_input_kind") == "storm_estimate",
                                   label + ": no-EF21 client communication semantics differ", "compression")
                    self.check(row["round"] == t and row["client_index"] == i,
                               label + ": compression row order differs", "compression")
                    self.check(row["dimension"] == dimension and row["selected_coordinate_budget"] == k
                               and 0 <= row["actual_nonzeros"] <= k,
                               label + ": Top-k coordinate budget differs", "compression")
                    self.check(row["gradient_evaluations_observed"] == (1 if run["variant"] == "polyak" else 2),
                               label + ": existing gradient count differs", "compression")
                    for key, value in row.items():
                        self.check(value is None or finite(value), label + ": nonfinite client compression/" + key, "compression")
                    denominator, numerator = row["delta_squared_norm"], row["compression_error_squared_norm"]
                    self.check(denominator >= 0 and numerator >= 0, label + ": negative compression energy", "compression")
                    self.close(row["compression_error_ratio"], numerator / denominator if denominator > 0 else None,
                               label + ": client relative error", "compression")
                    self.close(denominator, numerator + row["compressed_squared_norm"],
                               label + ": orthogonal Top-k projection energy identity", "compression", rtol=1e-7)
                    self.close(row["ef21_tracking_mse_per_coordinate"], row["ef21_tracking_squared_norm"] / dimension,
                               label + ": message approximation MSE normalization", "compression")
                    self.close(row["ef21_tracking_norm"] ** 2, row["ef21_tracking_squared_norm"],
                               label + ": message approximation norm", "compression")
                    if run["variant"] == "no_ef21":
                        self.close(row["ef21_tracking_squared_norm"], numerator,
                                   label + ": direct-message residual must equal compression residual", "compression", rtol=1e-7)
                    if run["variant"] == "polyak":
                        for key in ("gradient_drift_norm", "storm_correction_norm", "storm_vs_polyak_delta_norm"):
                            self.check(row[key] is None, label + ": Polyak STORM diagnostics must be null", "compression")
                    else:
                        for root in ("gradient_drift", "storm_correction", "storm_vs_polyak_delta"):
                            self.close(row[root + "_norm"] ** 2, row[root + "_squared_norm"],
                                       label + ": diagnostic norm identity/" + root, "compression")
                        drift_sum += row["gradient_drift_norm"]
                        correction_sum += row["storm_vs_polyak_delta_norm"]
                    delta_sum += denominator
                    error_sum += numerator
                    tracking_sum += row["ef21_tracking_mse_per_coordinate"]
                    self.counts["compression_client_rows"] += 1
                measured = round_rows[t]
                expected = dict(
                    compression_delta_sq_sum=delta_sum, compression_error_sq_sum=error_sum,
                    compression_relative_error=error_sum / delta_sum if delta_sum > 0 else None,
                    tracking_mse=tracking_sum / count,
                    gradient_drift_norm=None if run["variant"] == "polyak" else drift_sum / count,
                    storm_vs_polyak_delta_norm=None if run["variant"] == "polyak" else correction_sum / count,
                )
                for key, value in expected.items():
                    self.close(measured.get(key), value, label + ": round aggregate/" + key, "compression")
                    if t in metrics:
                        self.close(metrics[t].get(key), value, label + ": evaluation aggregate/" + key, "compression")
            self.check(next(reader, None) is None, label + ": extra compression client rows", "compression")

    def verify_run(self, run, phase, setting, seed, variant, torch):
        label = "final/seed={}/{}".format(seed, variant)
        rounds = self.protocol["final_rounds"]
        self.check(run.get("status") == "complete" and run.get("phase") == phase
                   and run.get("seed") == seed and run.get("variant") == variant,
                   label + ": incomplete/wrong run", "run_identity")
        self.check(run.get("setting") == setting, label + ": shared setting differs", "run_identity")
        if "origin" in run:
            self.check(run["origin"] == "new_training", label + ": CNN experiment must use new training", "run_identity")
        metrics = run["metrics"]
        self.check([row["round"] for row in metrics] == self.protocol["evaluation_rounds"],
                   label + ": full evaluation schedule differs", "run_identity")
        metrics_by_round = {row["round"]: row for row in metrics}
        for row in metrics:
            for key, value in row.items():
                self.check(value is None or finite(value), label + ": nonfinite metric/" + key, "metrics")
            self.check(row["parameter_count"] == PARAMETER_COUNT, label + ": incorrect CNN parameter count", "architecture")
            self.close(row["l1_penalty"], setting["prox_lam"] * row["l1_norm"], label + ": L1 penalty", "objective")
            self.close(row["train_objective"], row["train_ce"] + row["l1_penalty"], label + ": shared composite objective", "objective")
            for kind in ("exact_zero", "near_zero"):
                self.close(row[kind + "_fraction"], row[kind + "_count"] / row["parameter_count"],
                           label + ": sparsity/" + kind, "objective")
            self.check(0 <= row["test_accuracy"] <= 1 and "validation_ce" not in row,
                       label + ": incorrect test metric", "metrics")
        self.compare_csv(run, metrics, label)
        self.compare_text_log(run, metrics, phase, rounds, label)
        observations = self.round_rows(run, label)
        self.verify_compression(run, metrics_by_round, rounds, label, observations)
        self.verify_gradients(run, metrics_by_round, rounds, phase, label)
        self.verify_checkpoint(run, rounds, phase, label, torch)
        timing = run["timing"]
        for key in ("initialization_seconds", "training_update_seconds", "evaluation_seconds", "diagnostic_seconds", "total_seconds"):
            self.check(finite(timing[key]) and timing[key] >= 0, label + ": invalid timer/" + key, "timing")
        self.close(timing["training_update_seconds"], sum(row["update_seconds"] for row in observations.values()),
                   label + ": every-round update timer sum", "timing")
        for total, field in (("evaluation_seconds", "evaluation_seconds"), ("diagnostic_seconds", "diagnostic_seconds")):
            self.close(timing[total], sum(row[field] for row in metrics), label + ": timer sum/" + total, "timing")
        self.check(timing["total_seconds"] + 1e-6 >= sum(value for key, value in timing.items() if key != "total_seconds"),
                   label + ": total time too small", "timing")
        self.check(run["compressor"]["k"] == max(1, int(PARAMETER_COUNT * setting["compress_ratio"])),
                   label + ": compressor k differs", "compression")
        self.close(run["compressor"]["contraction_alpha"], run["compressor"]["k"] / PARAMETER_COUNT,
                   label + ": contraction alpha differs", "compression")
        self.counts["final_runs"] += 1
        values = {name: metrics[-1][name] for name in SUMMARY_METRICS if name in metrics[-1]}
        values.update({name: run["grad_diagnostics"][-1][name] for name in
                       ("estimator_mse", "tracking_mse", "prox_gradient_mapping_sq", "true_grad_mean_norm")})
        values.update(timing)
        values.update(compress_ratio=setting["compress_ratio"], compression_k=run["compressor"]["k"],
                      contraction_alpha=run["compressor"]["contraction_alpha"])
        self.final_values[variant][seed] = values

    def verify_checkpoint(self, run, rounds, phase, label, torch):
        super().verify_checkpoint(run, rounds, phase, label, torch)
        checkpoint = torch.load(str(self.path(run["final_checkpoint"])), map_location="cpu")
        state = checkpoint["model_state_dict"]
        expected_shapes = {
            "conv1.weight": (16, 1, 3, 3), "conv1.bias": (16,),
            "conv2.weight": (32, 16, 3, 3), "conv2.bias": (32,),
            "fc1.weight": (128, 2048), "fc1.bias": (128,),
            "fc2.weight": (10, 128), "fc2.bias": (10,),
        }
        self.check(set(state) == set(expected_shapes), label + ": original CNN layer names differ", "architecture")
        for name, shape in expected_shapes.items():
            self.check(name in state and tuple(state[name].shape) == shape,
                       label + ": original CNN shape differs/" + name, "architecture")

    def verify_pairing(self):
        keys = ("train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy", "test_ce",
                "exact_zero_count", "near_zero_count", "parameter_count", "l2_norm")
        hashes = []
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            self.check(len({group[variant]["initialization_sha256"] for variant in VARIANTS}) == 1,
                       "Unpaired CNN initialization/seed={}".format(seed), "pairing")
            hashes.append(group["full"]["initialization_sha256"])
            for variant in VARIANTS:
                self.check(group[variant]["setting"] == self.protocol["shared_setting"],
                           "Variant changed shared hyperparameters", "pairing")
                for key in keys:
                    self.close(group[variant]["metrics"][0][key], group["full"]["metrics"][0][key],
                               "Initial metric pairing seed={}/{}".format(seed, key), "pairing")
                initial_diagnostic = group[variant]["grad_diagnostics"][0]
                reference_diagnostic = group["full"]["grad_diagnostics"][0]
                for key in ("estimator_mse", "true_grad_mean_norm", "true_grad_mean_sq"):
                    if key in reference_diagnostic:
                        self.close(initial_diagnostic.get(key), reference_diagnostic[key],
                                   "Initial exact-gradient/estimator pairing seed={}/{}".format(seed, key), "pairing")
                for hash_key in ("initial_estimator_sha256", "initial_v_sha256", "batch_sequence_sha256"):
                    if hash_key in group["full"]:
                        self.check(group[variant].get(hash_key) == group["full"][hash_key],
                                   "Unpaired seed={}/{}".format(seed, hash_key), "pairing")
        self.check(len(set(hashes)) == len(SEEDS), "Distinct seeds share initialization", "pairing")

    def verify(self):
        import torch
        torch.set_num_threads(1)
        self.verify_hashes()
        self.verify_protocol_and_split()
        self.check(set(self.results["final_runs"]) == {str(seed) for seed in SEEDS}, "Final seed groups differ", "protocol")
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            self.check(set(group) == set(VARIANTS), "Missing final CNN variants", "protocol")
            for variant in VARIANTS:
                try:
                    self.verify_run(group[variant], "final", self.protocol["shared_setting"], seed, variant, torch)
                except Exception as error:
                    self.check(False, "Run seed={}/{} verification exception: {!r}".format(seed, variant, error), "exception")
        self.verify_pairing()
        self.check(self.counts["final_runs"] == 20 and self.counts["final_xT_checkpoints"] == 20,
                   "Not all twenty CNN runs/final checkpoints traversed", "protocol")
        self.check(self.results.get("protected_original_files_unchanged") is True,
                   "Runner did not confirm protected originals unchanged", "protected_original_files")

    def write_summaries(self):
        endpoints, summaries, paired = [], [], []
        for variant in VARIANTS:
            for seed in SEEDS:
                endpoints.append(dict(seed=seed, variant=variant,
                                      **{key: self.final_values[variant][seed].get(key) for key in SUMMARY_METRICS}))
            row = dict(variant=variant, label=self.results["variants"][variant], model="cnn", n_seeds=5,
                       seeds="42;43;44;45;46", tuning_budget=0, standard_deviation="sample SD, ddof=1", **SHARED_VALUES)
            for key in SUMMARY_METRICS:
                mean, sd, n = mean_sd([self.final_values[variant][seed].get(key) for seed in SEEDS])
                row.update({key + "_mean": mean, key + "_sd": sd, key + "_n": n})
            summaries.append(row)
            if variant != "full":
                comparison = dict(variant=variant, reference="full", n_pairs=5,
                                  difference_definition="variant_minus_full", standard_deviation="sample SD of paired differences, ddof=1")
                for key in SUMMARY_METRICS:
                    differences = [self.final_values[variant][seed][key] - self.final_values["full"][seed][key]
                                   for seed in SEEDS if finite(self.final_values[variant][seed].get(key))
                                   and finite(self.final_values["full"][seed].get(key))]
                    mean, sd, n = mean_sd(differences)
                    comparison.update({key + "_mean_difference": mean, key + "_sd_difference": sd, key + "_n": n})
                paired.append(comparison)
        for name, rows in (("verified_final_endpoints.csv", endpoints), ("final_summary.csv", summaries),
                           ("paired_final_summary.csv", paired)):
            with (self.out / name).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    verifier = CNNComponentVerifier(args.input)
    collisions = [name for name in OUTPUT_NAMES if (verifier.out / name).exists()]
    if collisions:
        parser.error("Verification never overwrites outputs: " + ", ".join(collisions))
    try:
        verifier.verify()
    except Exception as error:
        verifier.check(False, "Verification stopped: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    if passed:
        verifier.write_summaries()
    report = dict(
        status="passed" if passed else "failed", smoke=verifier.smoke, experiment=EXPERIMENT,
        generated_at_utc=datetime.now(timezone.utc).isoformat(), input=str(verifier.input),
        input_sha256=sha256(verifier.input), verifier_sha256=sha256(Path(__file__)),
        elapsed_seconds=time.perf_counter() - started, total_checks=sum(verifier.checks.values()),
        checks_by_category=dict(verifier.checks), failure_count=verifier.failure_count,
        failures=verifier.failures, warnings=verifier.warnings, counts=dict(verifier.counts), evidence=verifier.evidence,
        limitations=[
            "Recomputes logged per-client aggregations and final checkpoint norms; intermediate vectors were not saved.",
            "No-EF21 tracking_mse is the direct-message approximation residual ||TopK(v)-v||^2/d, not an EF21-memory state.",
            "Compression ratios use different inputs by design: EF21 difference v-g, direct upload v.",
            "Final summaries use xT, never the separately saved history-sampled output.",
        ], summary_files=list(OUTPUT_NAMES[1:]) if passed else [],
    )
    with (verifier.out / OUTPUT_NAMES[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(status=report["status"], checks=report["total_checks"], failures=report["failure_count"],
                          counts=report["counts"], report=str(verifier.out / OUTPUT_NAMES[0])), ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Verify shared-pilot raw artifacts and summarize five paired final seeds.

This reader imports no training or plotting modules, runs no model training,
and loads checkpoint tensors on CPU only. It creates three new files and
never overwrites existing artifacts. Source drift is allowed for smoke only.

    python verify_component_pilot.py --input PATH/component_pilot_results.json
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time


SOURCE = Path(__file__).resolve().parent
VARIANTS = ("full", "polyak", "subgradient", "random_contractive")
SEEDS = (42, 43, 44, 45, 46)
OUTPUT_NAMES = ("validation_report.json", "final_summary.csv", "paired_final_summary.csv")
SUMMARY_METRICS = (
    "train_objective", "train_ce", "test_accuracy", "test_ce", "l1_norm", "l1_penalty",
    "exact_zero_fraction", "near_zero_fraction", "estimator_mse", "tracking_mse",
    "prox_gradient_mapping_sq", "true_grad_mean_norm", "compression_relative_error",
    "compress_ratio", "compression_k", "contraction_alpha", "initialization_seconds",
    "training_update_seconds", "evaluation_seconds", "diagnostic_seconds", "total_seconds",
)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def payload_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mean_sd(values):
    values = [float(value) for value in values if finite(value)]
    if not values:
        return None, None, 0
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else None
    return mean, sd, len(values)


def expected_candidates():
    result = []
    for gamma in (0.005, 0.01, 0.03):
        for beta in (0.03, 0.1):
            result.append(dict(
                id="g{}_b{}".format(str(gamma).replace(".", "p"), str(beta).replace(".", "p")),
                purpose="shared_gamma_beta_selection", gamma=gamma, beta=beta,
                prox_lam=0.001, compress_ratio=0.1,
            ))
    result += [dict(id="lambda_{}".format(lam), purpose="lambda_sensitivity_only",
                    gamma=0.01, beta=0.1, prox_lam=lam, compress_ratio=0.1)
               for lam in (0.003, 0.01)]
    result += [dict(id="ratio_{}".format(ratio), purpose="compression_sensitivity_only",
                    gamma=0.01, beta=0.1, prox_lam=0.001, compress_ratio=ratio)
               for ratio in (0.05, 0.01)]
    return result


class Verifier:
    def __init__(self, input_path, allow_source_drift=False, manifest=None):
        self.input = Path(input_path).resolve()
        self.out = self.input.parent
        self.results = read_json(self.input)
        self.protocol = self.results["protocol"]
        self.smoke = self.protocol.get("smoke") is True
        if allow_source_drift and not self.smoke:
            raise ValueError("--allow-source-drift is permitted only for smoke experiments")
        self.allow_source_drift = allow_source_drift
        self.manifest = manifest
        self.checks, self.counts = Counter(), Counter()
        self.failures, self.warnings, self.evidence = [], [], {}
        self.failure_count = 0
        self.final_values = {variant: {} for variant in VARIANTS}

    def check(self, condition, label, category="artifact"):
        self.checks[category] += 1
        if not condition:
            self.failure_count += 1
            if len(self.failures) < 200:
                self.failures.append(label)
        return bool(condition)

    def close(self, actual, expected, label, category="formula", rtol=1e-8, atol=1e-12):
        if expected is None:
            return self.check(actual is None, label + ": expected null", category)
        return self.check(
            finite(actual) and finite(expected)
            and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol),
            label + ": {} != {}".format(actual, expected), category,
        )

    def path(self, relative):
        path = (self.out / relative).resolve()
        if self.out not in path.parents:
            raise ValueError("Artifact escapes the experiment directory: " + str(relative))
        return path

    def hash_map(self, expected, category, root=None, source_exception=False):
        mismatches = []
        for name, expected_hash in expected.items():
            path = root / name if root is not None else Path(name)
            matches = path.is_file() and sha256(path) == expected_hash
            if not matches:
                mismatches.append(str(path))
            if source_exception and self.allow_source_drift:
                self.checks[category] += 1
            else:
                self.check(matches, category + " hash changed or missing: " + str(path), category)
        self.evidence[category] = dict(file_count=len(expected), mismatches=mismatches)
        if mismatches and source_exception and self.allow_source_drift:
            self.warnings.append("Smoke-only source-drift exception: " + ", ".join(mismatches))

    def verify_hashes(self):
        self.hash_map(read_json(self.out / "protected_original_files.json"), "protected_original_files")
        sources = self.protocol.get("source_sha256", {})
        self.check(len(sources) >= 4, "Frozen source map is incomplete", "frozen_sources")
        self.hash_map(sources, "frozen_sources", SOURCE, source_exception=True)
        data = self.protocol.get("data_file_sha256")
        if data is None and self.smoke:
            self.warnings.append("Legacy smoke protocol has no raw-MNIST hash manifest.")
        else:
            self.check(bool(data), "Raw-MNIST hash manifest missing", "dataset_hashes")
            self.hash_map(data or {}, "dataset_hashes", Path(self.protocol["data_root"]))
        if self.manifest:
            manifest = read_json(self.manifest)
            mapping = manifest.get("source_sha256", manifest.get("sources", manifest))
            self.hash_map(mapping, "external_source_manifest", SOURCE, source_exception=True)

    def verify_protocol_and_split(self):
        p = self.protocol
        self.check(self.results.get("status") == "complete", "Experiment is not complete", "protocol")
        self.check(set(self.results.get("variants", {})) == set(VARIANTS), "Incorrect four variants", "protocol")
        self.check(p["pilot_candidates"] == expected_candidates(), "Candidate grid differs", "protocol")
        self.check(p["pilot_budget_rounds_per_variant"] == 10 * p["pilot_rounds"], "Unequal pilot budget", "protocol")
        self.check(p["final_seeds"] == list(SEEDS), "Incorrect five final seeds", "protocol")
        self.check(p["aggregator"] == "CWTM" and p["attack"] == "compressed_increment_IPM", "Unexpected task/attack", "protocol")
        self.close(p["attack_strength"], 0.1, "IPM strength", "protocol")
        self.check(p.get("honest_initialization_all_clients") is True, "Initialization policy differs", "protocol")
        if not self.smoke:
            expected = dict(clients=20, attack_num=9, batch_size=8, training_pool_size=60000,
                            test_size=10000, pilot_rounds=300, final_rounds=1000, validation_size=2000)
            for name, value in expected.items():
                self.check(p.get(name) == value, "Formal protocol/" + name + " differs", "protocol")
        final = read_json(self.out / "final_client_partition.json")
        split = read_json(self.out / "pilot_data_split.json")
        self.check(payload_digest(final) == p["final_partition_sha256"], "Final partition hash differs", "split")
        self.check(payload_digest(split) == p["pilot_split_sha256"], "Pilot split hash differs", "split")
        indices, pilot, held_out = final["client_indices"], split["pilot_client_indices"], split["validation_indices"]
        self.check(len(indices) == len(pilot) == p["clients"], "Partition client count differs", "split")
        self.check(len(held_out) == len(set(held_out)) == p["validation_size"], "Validation size/uniqueness differs", "split")
        validation = set(held_out)
        for i, (original, reduced) in enumerate(zip(indices, pilot)):
            self.check(not set(reduced).intersection(validation), "Validation leaks into client {}".format(i), "split")
            self.check(reduced == [j for j in original if j not in validation], "Pilot removal differs/client={}".format(i), "split")
            self.check(len(set(original)) == len(original), "Within-client repeated indices", "split")
            self.check(all(isinstance(j, int) and 0 <= j < p["training_pool_size"] for j in original), "Invalid sample index", "split")
        self.check(p["pilot_samples_per_client"] == list(map(len, pilot)), "Pilot sample counts differ", "split")
        self.check(p["final_samples_per_client"] == list(map(len, indices)), "Final sample counts differ", "split")
        self.check(split["final_refits_validation"] and p["final_refits_validation"], "Final refit policy differs", "split")
        self.final_indices, self.pilot_indices = indices, pilot

    def compare_csv(self, run, metrics, label):
        with self.path(run["csv_log"]).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for index, expected in enumerate(metrics):
                row = next(reader, None)
                if not self.check(row is not None, label + ": truncated metric CSV", "metric_csv"):
                    return
                self.check(set(row) == set(expected), label + ": metric CSV columns differ", "metric_csv")
                for key, value in expected.items():
                    saved = row.get(key)
                    if value is None:
                        self.check(saved == "", label + ": CSV null marker/" + key, "metric_csv")
                    elif isinstance(value, (int, float)):
                        try:
                            parsed = float(saved)
                        except (TypeError, ValueError):
                            parsed = None
                        self.close(parsed, value, label + ": CSV round {}/{}".format(index, key),
                                   "metric_csv", rtol=1e-12, atol=1e-15)
                    else:
                        self.check(saved == str(value), label + ": CSV value/" + key, "metric_csv")
                self.counts["metric_csv_rows"] += 1
            self.check(next(reader, None) is None, label + ": extra CSV rows", "metric_csv")

    def compare_text_log(self, run, metrics, phase, rounds, label):
        with self.path(run["text_log"]).open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            self.check(header["phase"] == phase and header["seed"] == run["seed"]
                       and header["rounds"] == rounds, label + ": text header differs", "text_log")
            config = header["config"]
            for key in ("gamma", "beta", "prox_lam", "compress_ratio"):
                self.close(config[key], run["setting"][key], label + ": config/" + key, "pairing")
            self.check(config["variant"] == run["variant"] and config["batch_size"] == self.protocol["batch_size"], label + ": variant/batch differs", "pairing")
            self.check(config["data_seed"] == run["seed"] and config["compression_seed"] == 1000000 + run["seed"] * self.protocol["clients"], label + ": RNG pairing differs", "pairing")
            self.check(config["attack_type"] == "ipm" and config["attack_num"] == self.protocol["attack_num"]
                       and config["robust_agg"] == "cwtm" and config["prox_type"] == "l1", label + ": attack/aggregation/L1 differs", "pairing")
            for expected in metrics:
                line = next(stream, None)
                self.check(line is not None and json.loads(line) == expected, label + ": JSON-lines round {} differs".format(expected["round"]), "text_log")
                self.counts["metric_json_lines"] += 1
            trailer = json.loads(next(stream))
            self.check(trailer.get("status") == "complete" and trailer.get("timing") == run["timing"]
                       and trailer.get("final_parameter_sha256") == run["final_parameter_sha256"], label + ": trailer differs", "text_log")
            self.check(not any(line.strip() for line in stream), label + ": extra text records", "text_log")

    def verify_compression(self, run, metrics, rounds, label):
        count = self.protocol["clients"] - self.protocol["attack_num"]
        first = self.protocol["attack_num"]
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
                    row = {key: None if value == "" else float(value) for key, value in raw.items()}
                    self.check(row["round"] == t and row["client_index"] == i, label + ": compression ordering differs", "compression")
                    self.check(row["dimension"] == dimension and row["selected_coordinate_budget"] == k
                               and 0 <= row["actual_nonzeros"] <= k, label + ": coordinate budget differs", "compression")
                    self.check(row["gradient_evaluations_observed"] == (1 if run["variant"] == "polyak" else 2), label + ": gradient count differs", "compression")
                    for key, value in row.items():
                        self.check(value is None or finite(value), label + ": nonfinite compression/" + key, "compression")
                    denominator, numerator = row["delta_squared_norm"], row["compression_error_squared_norm"]
                    self.check(denominator >= 0 and numerator >= 0, label + ": negative energy", "compression")
                    self.close(row["compression_error_ratio"], numerator / denominator if denominator > 0 else None, label + ": local ratio", "compression")
                    self.close(denominator, numerator + row["compressed_squared_norm"], label + ": projection energy identity", "compression")
                    self.close(row["ef21_tracking_mse_per_coordinate"], row["ef21_tracking_squared_norm"] / dimension, label + ": tracking MSE normalization", "compression")
                    self.close(row["ef21_tracking_norm"] ** 2, row["ef21_tracking_squared_norm"], label + ": tracking norm", "compression")
                    if run["variant"] == "polyak":
                        for key in ("gradient_drift_norm", "storm_correction_norm", "storm_vs_polyak_delta_norm"):
                            self.check(row[key] is None, label + ": Polyak STORM field must be null", "compression")
                    else:
                        self.close(row["gradient_drift_norm"] ** 2, row["gradient_drift_squared_norm"], label + ": drift norm", "compression")
                        self.close(row["storm_correction_norm"] ** 2, row["storm_correction_squared_norm"], label + ": STORM norm", "compression")
                        self.close(row["storm_vs_polyak_delta_norm"] ** 2, row["storm_vs_polyak_delta_squared_norm"], label + ": difference norm", "compression")
                        self.close(row["storm_vs_polyak_delta_squared_norm"], (1 - run["setting"]["beta"]) ** 2 * row["gradient_drift_squared_norm"], label + ": STORM/Polyak identity", "compression", rtol=1e-5)
                        drift_sum += row["gradient_drift_norm"]
                        correction_sum += row["storm_vs_polyak_delta_norm"]
                    delta_sum += denominator
                    error_sum += numerator
                    tracking_sum += row["ef21_tracking_mse_per_coordinate"]
                    self.counts["compression_client_rows"] += 1
                measured = metrics[t]
                self.close(measured["compression_delta_sq_sum"], delta_sum, label + ": delta sum", "compression")
                self.close(measured["compression_error_sq_sum"], error_sum, label + ": error sum", "compression")
                self.close(measured["compression_relative_error"], error_sum / delta_sum if delta_sum > 0 else None, label + ": micro ratio", "compression")
                self.close(measured["tracking_mse"], tracking_sum / count, label + ": tracking mean", "compression")
                self.close(measured["gradient_drift_norm"], None if run["variant"] == "polyak" else drift_sum / count, label + ": drift mean", "compression")
                self.close(measured["storm_vs_polyak_delta_norm"], None if run["variant"] == "polyak" else correction_sum / count, label + ": estimator difference mean", "compression")
            self.check(next(reader, None) is None, label + ": extra compression rows", "compression")

    def verify_gradients(self, run, metrics, rounds, phase, label):
        every = self.protocol["diagnostic_every"]
        expected_rounds = sorted(set([0, rounds] + list(range(every, rounds + 1, every))))
        diagnostics = run["grad_diagnostics"]
        self.check([item["round"] for item in diagnostics] == expected_rounds, label + ": gradient schedule differs", "gradient_diagnostics")
        counts = self.pilot_indices if phase == "pilot" else self.final_indices
        first, honest = self.protocol["attack_num"], self.protocol["clients"] - self.protocol["attack_num"]
        with self.path(run["gradient_log"]).open(encoding="utf-8") as stream:
            for diagnostic in diagnostics:
                line = next(stream, None)
                self.check(line is not None and json.loads(line) == diagnostic, label + ": gradient JSON-lines differs", "gradient_diagnostics")
                dimension = diagnostic["dimension"]
                self.check(diagnostic["client_count"] == honest and len(diagnostic["clients"]) == honest, label + ": gradient client count differs", "gradient_diagnostics")
                self.check(dimension == metrics[0]["parameter_count"], label + ": gradient dimension differs", "gradient_diagnostics")
                self.close(diagnostic["prox_lam"], run["setting"]["prox_lam"], label + ": mapping L1", "gradient_diagnostics")
                self.close(diagnostic["mapping_step"], self.protocol["mapping_step"], label + ": mapping step", "gradient_diagnostics")
                squared_estimator = squared_tracking = 0.0
                for expected_i, client in enumerate(diagnostic["clients"], first):
                    self.check(client["client_index"] == expected_i and client["sample_count"] == len(counts[expected_i]), label + ": gradient sample count differs", "gradient_diagnostics")
                    for key, value in client.items():
                        self.check(finite(value), label + ": nonfinite local gradient/" + key, "gradient_diagnostics")
                    self.close(client["estimator_mse"], client["estimator_squared_norm"] / dimension, label + ": local estimator normalization", "gradient_diagnostics")
                    self.close(client["tracking_mse"], client["tracking_squared_norm"] / dimension, label + ": local tracking normalization", "gradient_diagnostics")
                    squared_estimator += client["estimator_squared_norm"]
                    squared_tracking += client["tracking_squared_norm"]
                self.close(diagnostic["estimator_mse"], squared_estimator / (honest * dimension), label + ": estimator aggregation", "gradient_diagnostics")
                self.close(diagnostic["tracking_mse"], squared_tracking / (honest * dimension), label + ": tracking aggregation", "gradient_diagnostics")
                self.close(diagnostic["true_grad_mean_norm"] ** 2, diagnostic["true_grad_mean_sq"], label + ": true gradient norm", "gradient_diagnostics")
                for name in ("estimator_mse", "tracking_mse", "true_grad_mean_norm", "prox_gradient_mapping_sq"):
                    self.check(finite(diagnostic[name]) and diagnostic[name] >= 0, label + ": invalid gradient/" + name, "gradient_diagnostics")
                if diagnostic["round"]:
                    self.close(diagnostic["tracking_mse"], metrics[diagnostic["round"]]["tracking_mse"], label + ": independent tracking measurement", "gradient_diagnostics", rtol=1e-5, atol=1e-12)
                self.counts["gradient_milestones"] += 1
            self.check(not any(line.strip() for line in stream), label + ": extra gradient records", "gradient_diagnostics")

    def verify_checkpoint(self, run, rounds, phase, label, torch):
        path = self.path(run["final_checkpoint"])
        self.check(path.name.endswith("_final_xT.pt") and path != self.path(run["sampled_output_checkpoint"]), label + ": final points to sampled output", "checkpoint")
        checkpoint = torch.load(str(path), map_location="cpu")
        self.check(checkpoint["round"] == rounds and checkpoint["phase"] == phase
                   and checkpoint["variant"] == run["variant"] and checkpoint["seed"] == run["seed"], label + ": checkpoint identity differs", "checkpoint")
        self.check(checkpoint["final_metrics"] == run["metrics"][-1] and checkpoint["setting"] == run["setting"], label + ": checkpoint metrics/settings differ", "checkpoint")
        hasher = hashlib.sha256()
        count = exact = near = 0
        l1 = l2sq = 0.0
        for name, tensor in checkpoint["model_state_dict"].items():
            self.check(tensor.device.type == "cpu" and bool(torch.isfinite(tensor).all()), label + ": invalid checkpoint tensor", "checkpoint")
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.detach().contiguous().numpy().tobytes())
            count += tensor.numel()
            exact += int((tensor == 0).sum())
            near += int((tensor.abs() <= self.protocol["near_zero_threshold"]).sum())
            l1 += tensor.double().abs().sum().item()
            l2sq += tensor.double().square().sum().item()
        self.check(hasher.hexdigest() == run["final_parameter_sha256"] == checkpoint["parameter_sha256"], label + ": final parameter SHA differs", "checkpoint")
        last = run["metrics"][-1]
        self.check(count == last["parameter_count"] and exact == last["exact_zero_count"] and near == last["near_zero_count"], label + ": checkpoint sparsity counts differ", "checkpoint")
        self.close(l1, last["l1_norm"], label + ": checkpoint L1 norm", "checkpoint", atol=1e-9)
        self.close(math.sqrt(l2sq), last["l2_norm"], label + ": checkpoint L2 norm", "checkpoint")
        self.close(exact / count, last["exact_zero_fraction"], label + ": checkpoint zero fraction", "checkpoint")
        self.close(near / count, last["near_zero_fraction"], label + ": checkpoint near zero fraction", "checkpoint")
        self.check(isinstance(run["sampled_output_round"], int) and 0 <= run["sampled_output_round"] <= rounds, label + ": sampled round invalid", "checkpoint")
        self.counts["final_xT_checkpoints"] += 1

    def verify_run(self, run, phase, setting, seed, variant, torch):
        label = "{}/{}/seed={}/{}".format(phase, setting["id"], seed, variant)
        rounds = self.protocol["pilot_rounds" if phase == "pilot" else "final_rounds"]
        self.check(run["status"] == "complete" and run["phase"] == phase
                   and run["variant"] == variant and run["seed"] == seed, label + ": incomplete/wrong run", "run_identity")
        self.check(run["setting"] == setting, label + ": setting differs", "run_identity")
        metrics = run["metrics"]
        self.check([row["round"] for row in metrics] == list(range(rounds + 1)), label + ": incomplete rounds", "run_identity")
        for row in metrics:
            for key, value in row.items():
                self.check(value is None or finite(value), label + ": nonfinite metric/" + key, "metrics")
            self.close(row["l1_penalty"], setting["prox_lam"] * row["l1_norm"], label + ": L1 penalty", "objective")
            self.close(row["train_objective"], row["train_ce"] + row["l1_penalty"], label + ": composite objective", "objective")
            self.close(row["exact_zero_fraction"], row["exact_zero_count"] / row["parameter_count"], label + ": exact sparsity", "objective")
            self.close(row["near_zero_fraction"], row["near_zero_count"] / row["parameter_count"], label + ": near sparsity", "objective")
            separate = (not any(key.startswith("test_") for key in row) if phase == "pilot"
                        else "test_accuracy" in row and "test_ce" in row and "validation_ce" not in row)
            self.check(separate, label + ": validation/test separation violated", "selection")
            self.check(0 <= row["validation_accuracy" if phase == "pilot" else "test_accuracy"] <= 1, label + ": invalid accuracy", "metrics")
        self.compare_csv(run, metrics, label)
        self.compare_text_log(run, metrics, phase, rounds, label)
        self.verify_compression(run, metrics, rounds, label)
        self.verify_gradients(run, metrics, rounds, phase, label)
        self.verify_checkpoint(run, rounds, phase, label, torch)
        timing = run["timing"]
        for key in ("initialization_seconds", "training_update_seconds", "evaluation_seconds", "diagnostic_seconds", "total_seconds"):
            self.check(finite(timing[key]) and timing[key] >= 0, label + ": invalid timing/" + key, "timing")
        for total, field in (("training_update_seconds", "update_seconds"), ("evaluation_seconds", "evaluation_seconds"), ("diagnostic_seconds", "diagnostic_seconds")):
            self.close(timing[total], sum(row[field] for row in metrics), label + ": timer sum/" + total, "timing")
        self.check(timing["total_seconds"] + 1e-6 >= sum(value for key, value in timing.items() if key != "total_seconds"), label + ": total time too small", "timing")
        self.counts[phase + "_runs"] += 1
        if phase == "final":
            values = {name: metrics[-1][name] for name in SUMMARY_METRICS if name in metrics[-1]}
            values.update({name: run["grad_diagnostics"][-1][name] for name in ("estimator_mse", "tracking_mse", "prox_gradient_mapping_sq", "true_grad_mean_norm")})
            values.update(timing)
            values.update(compress_ratio=setting["compress_ratio"], compression_k=run["compressor"]["k"], contraction_alpha=run["compressor"]["contraction_alpha"])
            self.final_values[variant][seed] = values

    def verify_selection_and_pairing(self):
        selection = self.results["selection"]
        candidates, tail = self.protocol["pilot_candidates"], min(50, self.protocol["pilot_rounds"])
        scored, pilot_initial_hashes = [], set()
        for order, candidate in enumerate(candidates):
            group = self.results["pilot_runs"][candidate["id"]]
            scores = {variant: sum(row["validation_ce"] for row in group[variant]["metrics"][-tail:]) / tail for variant in VARIANTS}
            score = sum(scores.values()) / len(VARIANTS)
            stored = next(row for row in selection["candidates"] if row["id"] == candidate["id"])
            self.close(stored["mean_validation_tail_ce"], score, candidate["id"] + ": selection score differs", "selection")
            for variant in VARIANTS:
                self.close(stored["validation_tail_ce_by_variant"][variant], scores[variant], candidate["id"] + ": variant score differs", "selection")
                pilot_initial_hashes.add(group[variant]["initialization_sha256"])
            eligible = candidate["purpose"] == "shared_gamma_beta_selection"
            self.check(stored["eligible_for_selection"] == eligible, candidate["id"] + ": eligibility differs", "selection")
            if eligible:
                scored.append((score, order, candidate))
        winner = min(scored, key=lambda item: (item[0], item[1]))[2]
        self.check(selection["selected_setting"] == winner and selection["tail_rounds"] == tail, "Independent selection differs", "selection")
        self.check(len(pilot_initial_hashes) == 1, "Pilot initializations are not paired", "pairing")
        lock_path = self.out / "pilot_selection.json"
        self.check(read_json(lock_path) == selection, "Selection lock differs from results", "selection")
        source = (SOURCE / "train_component_pilot.py").read_text(encoding="utf-8")
        self.check(0 <= source.find('write_json(out / "pilot_selection.json"') < source.find("test_data = test_features.to(device)"), "Runner does not lock before official test evaluation", "selection")
        first_final = min(self.path(run["csv_log"]).stat().st_ctime for group in self.results["final_runs"].values() for run in group.values())
        lock_time = lock_path.stat().st_ctime
        self.evidence["selection_lock_file_time"] = dict(lock_creation_time=lock_time, first_final_csv_creation_time=first_final,
                                                        lock_precedes_final=lock_time <= first_final + 1.0,
                                                        note="Auxiliary filesystem evidence, checked alongside frozen source and exact saved lock.")
        self.check(lock_time <= first_final + 1.0, "Selection lock created after final logs", "selection")
        paired_keys = ("train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy", "test_ce",
                       "exact_zero_count", "near_zero_count", "parameter_count", "l2_norm")
        hashes = []
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            self.check(len({group[variant]["initialization_sha256"] for variant in VARIANTS}) == 1, "Seed {} initial hashes unpaired".format(seed), "pairing")
            hashes.append(group["full"]["initialization_sha256"])
            for variant in VARIANTS:
                for key in paired_keys:
                    self.close(group[variant]["metrics"][0][key], group["full"]["metrics"][0][key], "Seed {} initial pairing/{}".format(seed, key), "pairing")
        self.check(len(set(hashes)) == len(SEEDS), "Different seeds share initialization", "pairing")
        self.evidence["selection"] = dict(selected_setting=winner, tail_rounds=tail, official_test_metrics_used=False,
                                          objective="equal four-variant weights; no full-method advantage-gap criterion")

    def verify(self):
        import torch
        torch.set_num_threads(1)
        self.verify_hashes()
        self.verify_protocol_and_split()
        self.check(set(self.results["pilot_runs"]) == {candidate["id"] for candidate in self.protocol["pilot_candidates"]}, "Pilot groups differ", "protocol")
        self.check(set(self.results["final_runs"]) == {str(seed) for seed in SEEDS}, "Final seed groups differ", "protocol")
        for candidate in self.protocol["pilot_candidates"]:
            group = self.results["pilot_runs"][candidate["id"]]
            self.check(set(group) == set(VARIANTS), "Missing pilot variants/" + candidate["id"], "protocol")
            for variant in VARIANTS:
                try:
                    self.verify_run(group[variant], "pilot", candidate, self.protocol["pilot_seed"], variant, torch)
                except Exception as error:
                    self.check(False, "Pilot {}/{} exception: {!r}".format(candidate["id"], variant, error), "exception")
        setting = self.results["selection"]["selected_setting"]
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            self.check(set(group) == set(VARIANTS), "Missing final variants/seed={}".format(seed), "protocol")
            for variant in VARIANTS:
                try:
                    self.verify_run(group[variant], "final", setting, seed, variant, torch)
                except Exception as error:
                    self.check(False, "Final seed={}/{} exception: {!r}".format(seed, variant, error), "exception")
        self.verify_selection_and_pairing()
        self.check(self.counts["pilot_runs"] == 40 and self.counts["final_runs"] == 20, "Not all 60 runs traversed", "protocol")
        self.check(self.results.get("protected_original_files_unchanged") is True, "Run did not confirm protected originals", "protected_original_files")

    def write_summaries(self):
        setting = self.results["selection"]["selected_setting"]
        rows, paired_rows = [], []
        for variant in VARIANTS:
            row = dict(variant=variant, label=self.results["variants"][variant], n_seeds=len(SEEDS),
                       seeds=";".join(map(str, SEEDS)), gamma=setting["gamma"], beta=setting["beta"],
                       prox_lam=setting["prox_lam"], standard_deviation="sample SD, ddof=1")
            for metric in SUMMARY_METRICS:
                mean, sd, count = mean_sd([self.final_values[variant][seed].get(metric) for seed in SEEDS])
                row.update({metric + "_mean": mean, metric + "_sd": sd, metric + "_n": count})
            rows.append(row)
            if variant != "full":
                paired = dict(variant=variant, reference="full", n_pairs=len(SEEDS),
                              difference_definition="variant_minus_full", standard_deviation="sample SD of paired differences, ddof=1")
                for metric in SUMMARY_METRICS:
                    differences = [
                        self.final_values[variant][seed][metric] - self.final_values["full"][seed][metric]
                        for seed in SEEDS if finite(self.final_values[variant][seed].get(metric))
                        and finite(self.final_values["full"][seed].get(metric))
                    ]
                    mean, sd, count = mean_sd(differences)
                    paired.update({metric + "_mean_difference": mean, metric + "_sd_difference": sd, metric + "_n": count})
                paired_rows.append(paired)
        for name, data in (("final_summary.csv", rows), ("paired_final_summary.csv", paired_rows)):
            with (self.out / name).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Optional independent frozen source hash map.")
    parser.add_argument("--allow-source-drift", action="store_true", help="Legacy smoke only; formal checks stay strict.")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    verifier = Verifier(args.input, args.allow_source_drift, args.manifest)
    collisions = [str(verifier.out / name) for name in OUTPUT_NAMES if (verifier.out / name).exists()]
    if collisions:
        parser.error("Verification never overwrites existing artifacts: " + ", ".join(collisions))
    try:
        verifier.verify()
    except Exception as error:
        verifier.check(False, "Verification stopped: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    if passed:
        verifier.write_summaries()
    report = dict(
        status="passed" if passed else "failed", smoke=verifier.smoke,
        formal_publication_results=not verifier.smoke, source_drift_allowed=args.allow_source_drift,
        generated_at_utc=datetime.now(timezone.utc).isoformat(), input=str(verifier.input),
        input_sha256=sha256(verifier.input), verifier_sha256=sha256(Path(__file__)),
        elapsed_seconds=time.perf_counter() - started, total_checks=sum(verifier.checks.values()),
        checks_by_category=dict(verifier.checks), failure_count=verifier.failure_count,
        failures=verifier.failures, warnings=verifier.warnings, counts=dict(verifier.counts), evidence=verifier.evidence,
        limitations=[
            "Recomputes saved per-client aggregations and checkpoint sparsity, not unlogged intermediate gradient/state vectors.",
            "Proximal-gradient mappings are checked for finiteness and settings; final checkpoints alone cannot reconstruct intermediate mappings.",
            "Final summaries use xT records/checkpoints, never separate random-history sampled outputs.",
        ],
        summary_files=list(OUTPUT_NAMES[1:]) if passed else [],
    )
    with (verifier.out / OUTPUT_NAMES[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(status=report["status"], checks=report["total_checks"], failures=report["failure_count"],
                          counts=report["counts"], warnings=report["warnings"],
                          report=str(verifier.out / OUTPUT_NAMES[0])), ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

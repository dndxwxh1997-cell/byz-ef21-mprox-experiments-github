"""Verify the fixed original-main four-component experiment without training.

Reuses the read-only artifact checks from verify_component_pilot, but has no
pilot, candidate selection or source-drift exception. It loads checkpoints on
CPU only and creates new verification/summary files without overwriting them.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from verify_component_pilot import (
    Verifier, VARIANTS, SEEDS, SUMMARY_METRICS, finite, mean_sd, payload_digest,
    read_json, sha256,
)


SOURCE = Path(__file__).resolve().parent
OUTPUT_NAMES = (
    "validation_report.json", "verified_final_endpoints.csv",
    "final_summary.csv", "paired_final_summary.csv",
)
FIXED_SETTING = dict(
    id="original_main", purpose="fixed_original_main_no_tuning",
    gamma=0.01, beta=0.1, prox_lam=1e-4, compress_ratio=0.1,
)


def expected_original_config(batch_size, attack_num):
    """Frozen values read from the existing train_comparison.make_config branch."""
    return dict(
        batch_size=batch_size, byzantine_attack=True, attack_num=attack_num,
        attack_type="ipm", robust_agg="cwtm", assumed_byz=attack_num,
        prox_lam=1e-4, gamma=0.01, beta=0.1, compress_method="topk",
        compress_ratio=0.1, prox_type="l1", krum_multi=4,
    )


class OriginalMainVerifier(Verifier):
    def __init__(self, input_path):
        super().__init__(input_path)

    def verify_hashes(self):
        protected = self.results.get("protected_files", {})
        frozen = self.results.get("source_hashes", {})
        self.check(bool(protected), "Protected file map is empty", "protected_original_files")
        self.check(bool(frozen), "Frozen training source map is empty", "frozen_sources")
        self.check(all(Path(path).is_absolute() for path in protected), "Protected paths must be absolute", "protected_original_files")
        self.check(all(Path(path).is_absolute() for path in frozen), "Source paths must be absolute", "frozen_sources")
        self.hash_map(protected, "protected_original_files")
        self.hash_map(frozen, "frozen_sources")
        self.check(any(Path(path).name == "train_component_original_main.py" for path in frozen),
                   "Training runner is absent from frozen source map", "frozen_sources")
        sidecar = self.out / "protected_original_files.json"
        if sidecar.exists():
            self.check(read_json(sidecar) == protected, "Protected sidecar differs from result manifest", "protected_original_files")
        for name, expected in self.protocol.get("source_sha256", {}).items():
            self.check(frozen.get(str((SOURCE / name).resolve())) == expected,
                       "Protocol source hash differs from top-level manifest/" + name, "frozen_sources")
        data = self.protocol.get("data_file_sha256")
        self.check(bool(data), "Raw-MNIST data hash map missing", "dataset_hashes")
        self.hash_map(data or {}, "dataset_hashes", Path(self.protocol["data_root"]))

    def verify_protocol_and_split(self):
        p = self.protocol
        self.check(self.results.get("status") == "complete", "Experiment is not complete", "protocol")
        self.check(p.get("experiment") == "fixed_original_main_component_ablation_v1", "Wrong experiment identity", "protocol")
        self.check(set(self.results.get("variants", {})) == set(VARIANTS), "Incorrect four variants", "protocol")
        self.check(p.get("shared_setting") == FIXED_SETTING, "Shared setting differs from original-main parameters", "protocol")
        self.check(p.get("tune_budget") == p.get("tuning_budget_per_variant") == 0,
                   "This experiment must have zero tuning budget", "protocol")
        self.check(not self.results.get("pilot_runs") and "selection" not in self.results,
                   "Unexpected pilot or selected hyperparameters", "protocol")
        self.check(p["original_main_config"] == expected_original_config(p["batch_size"], p["attack_num"]),
                   "Original main configuration differs from recorded fixed branch", "protocol")
        self.check(p["final_seeds"] == list(SEEDS), "Incorrect paired seeds", "protocol")
        self.check(p["dataset"].lower() == "mnist" and p["model"] == "linear"
                   and p["aggregator"] == "CWTM" and p["attack"] == "compressed_increment_IPM",
                   "Unexpected task/aggregation/attack", "protocol")
        self.close(p["attack_strength"], 0.1, "IPM strength", "protocol")
        self.check(p.get("honest_initialization_all_clients") is True, "Initialization policy differs", "protocol")
        self.check(p.get("L1_includes_bias") is True, "L1 must include biases", "protocol")
        self.close(p["mapping_step"], 0.01, "Mapping step", "protocol")
        self.close(p["near_zero_threshold"], 1e-5, "Near-zero threshold", "protocol")
        expected = (dict(clients=4, attack_num=1, batch_size=10, training_pool_size=256,
                         test_size=128, final_rounds=3, diagnostic_every=1) if self.smoke else
                    dict(clients=20, attack_num=9, batch_size=10, training_pool_size=10000,
                         test_size=1000, final_rounds=1000, diagnostic_every=100))
        for name, value in expected.items():
            self.check(p.get(name) == value, "Protocol/" + name + " differs", "protocol")
        rounds, every = p["final_rounds"], p["diagnostic_every"]
        schedule = sorted(set([0, rounds] + list(range(every, rounds + 1, every))))
        self.check(p["final_diagnostic_rounds"] == schedule, "Diagnostic schedule differs", "protocol")
        self.check(p.get("partition_seed") == 42, "Partition seed differs", "split")
        self.check(p.get("historical_partition_recovered") is False
                   and p.get("historical_hyperparameters_recorded") is False,
                   "Do not claim unrecorded historical assignments/hyperparameters were recovered", "protocol")
        partition = read_json(self.path(p["partition_file"]))
        self.check(payload_digest(partition) == p["final_partition_sha256"], "Partition hash differs", "split")
        indices = partition["client_indices"]
        size = p["training_pool_size"] // p["clients"]
        self.check(len(indices) == p["clients"], "Partition client count differs", "split")
        self.check(p["final_samples_per_client"] == [size] * p["clients"], "Declared local sample sizes differ", "split")
        for i, samples in enumerate(indices):
            self.check(len(samples) == len(set(samples)) == size,
                       "Local allocation size/uniqueness differs/client={}".format(i), "split")
            self.check(all(isinstance(index, int) and 0 <= index < p["training_pool_size"] for index in samples),
                       "Invalid local sample index", "split")
        self.final_indices = indices
        reference_path = Path(p["reference_task_file"])
        reference = read_json(reference_path)["config"]
        self.check(reference == p["reference_task_config"], "Reference original-task config changed", "protocol")
        if not self.smoke:
            for original, new in (("dataset", "dataset"), ("model", "model"), ("clients", "clients"),
                                  ("attack_num", "attack_num"), ("batch_size", "batch_size"),
                                  ("data_ceil", "training_pool_size"), ("test_ceil", "test_size"),
                                  ("epochs", "final_rounds")):
                actual, wanted = reference[original], p[new]
                self.check(str(actual).lower() == str(wanted).lower(),
                           "Original saved task differs/" + original, "protocol")
        self.evidence["fixed_protocol"] = dict(
            shared_setting=p["shared_setting"], tuning_budget=0,
            task_reference=str(reference_path), historical_partition_recovered=False,
            historical_lambda_not_in_old_JSON=True,
        )

    def verify_pairing(self):
        metric_keys = (
            "train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy",
            "test_ce", "exact_zero_count", "near_zero_count", "parameter_count", "l2_norm",
        )
        initial_hashes = []
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            hashes = {group[variant]["initialization_sha256"] for variant in VARIANTS}
            self.check(len(hashes) == 1, "Initial model hashes not paired/seed={}".format(seed), "pairing")
            initial_hashes.append(group["full"]["initialization_sha256"])
            for variant in VARIANTS:
                for key in metric_keys:
                    self.close(group[variant]["metrics"][0][key], group["full"]["metrics"][0][key],
                               "Initial metric pairing seed={}/{}".format(seed, key), "pairing")
                self.check(group[variant]["setting"] == FIXED_SETTING, "Variant changed shared hyperparameters", "pairing")
        self.check(len(set(initial_hashes)) == len(SEEDS), "Different seeds have identical initialization", "pairing")

    def verify(self):
        import torch
        torch.set_num_threads(1)
        self.verify_hashes()
        self.verify_protocol_and_split()
        self.check(set(self.results["final_runs"]) == {str(seed) for seed in SEEDS},
                   "Final seed groups differ", "protocol")
        for seed in SEEDS:
            group = self.results["final_runs"][str(seed)]
            self.check(set(group) == set(VARIANTS), "Missing variants/seed={}".format(seed), "protocol")
            for variant in VARIANTS:
                try:
                    self.verify_run(group[variant], "final", FIXED_SETTING, seed, variant, torch)
                except Exception as error:
                    self.check(False, "Run seed={}/{} verification exception: {!r}".format(seed, variant, error), "exception")
        self.verify_pairing()
        self.check(self.counts["final_runs"] == 20 and self.counts["final_xT_checkpoints"] == 20,
                   "Not all 20 final runs/checkpoints traversed", "protocol")
        self.check(self.results.get("protected_original_files_unchanged") is True,
                   "Run did not confirm protected originals", "protected_original_files")

    def write_summaries(self):
        endpoints, summaries, paired_summaries = [], [], []
        for variant in VARIANTS:
            for seed in SEEDS:
                endpoints.append(dict(seed=seed, variant=variant,
                                      **{metric: self.final_values[variant][seed].get(metric) for metric in SUMMARY_METRICS}))
            row = dict(variant=variant, label=self.results["variants"][variant], n_seeds=5,
                       seeds="42;43;44;45;46", gamma=0.01, beta=0.1, prox_lam=1e-4,
                       tuning_budget=0, standard_deviation="sample SD, ddof=1")
            for metric in SUMMARY_METRICS:
                mean, sd, count = mean_sd([self.final_values[variant][seed].get(metric) for seed in SEEDS])
                row.update({metric + "_mean": mean, metric + "_sd": sd, metric + "_n": count})
            summaries.append(row)
            if variant != "full":
                pair = dict(variant=variant, reference="full", n_pairs=5,
                            difference_definition="variant_minus_full", standard_deviation="sample SD of paired differences, ddof=1")
                for metric in SUMMARY_METRICS:
                    differences = [
                        self.final_values[variant][seed][metric] - self.final_values["full"][seed][metric]
                        for seed in SEEDS if finite(self.final_values[variant][seed].get(metric))
                        and finite(self.final_values["full"][seed].get(metric))
                    ]
                    mean, sd, count = mean_sd(differences)
                    pair.update({metric + "_mean_difference": mean, metric + "_sd_difference": sd, metric + "_n": count})
                paired_summaries.append(pair)
        for name, rows in (("verified_final_endpoints.csv", endpoints), ("final_summary.csv", summaries),
                           ("paired_final_summary.csv", paired_summaries)):
            with (self.out / name).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    verifier = OriginalMainVerifier(args.input)
    existing = [name for name in OUTPUT_NAMES if (verifier.out / name).exists()]
    if existing:
        parser.error("Verification never overwrites existing outputs: " + ", ".join(existing))
    try:
        verifier.verify()
    except Exception as error:
        verifier.check(False, "Verification stopped: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    if passed:
        verifier.write_summaries()
    report = dict(
        status="passed" if passed else "failed", smoke=verifier.smoke,
        fixed_original_main_settings=True, tuning_budget=0,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        input=str(verifier.input), input_sha256=sha256(verifier.input),
        verifier_sha256=sha256(Path(__file__)), verifier_dependency_sha256=sha256(SOURCE / "verify_component_pilot.py"),
        elapsed_seconds=time.perf_counter() - started,
        total_checks=sum(verifier.checks.values()), checks_by_category=dict(verifier.checks),
        failure_count=verifier.failure_count, failures=verifier.failures,
        warnings=verifier.warnings, counts=dict(verifier.counts), evidence=verifier.evidence,
        summary_files=list(OUTPUT_NAMES[1:]) if passed else [],
        limitations=[
            "Intermediate gradient/state vectors were not saved; their recorded per-client aggregations are checked, not retrained.",
            "Mapping values are checked for finiteness and settings; only final xT models are available as full checkpoints.",
            "Old JSON files do not certify historical lambda or recover historical allocation indices.",
        ],
    )
    with (verifier.out / OUTPUT_NAMES[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(status=report["status"], checks=report["total_checks"],
                          failures=report["failure_count"], counts=report["counts"],
                          report=str(verifier.out / OUTPUT_NAMES[0]))))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

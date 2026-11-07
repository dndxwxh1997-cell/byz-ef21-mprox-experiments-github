"""Stdlib checks for unchanged controls, provenance and SGDM beta semantics."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from verify_component_original_main import FIXED_SETTING, expected_original_config
from verify_component_pilot import payload_digest, sha256
from verify_component_sgdm_polyak import (
    SGDMPolyakVerifier, EXPERIMENT, MOMENTUM_CONVENTION, MOMENTUM_FORMULA,
    ARTIFACT_KEYS, REUSED_VARIANTS, VARIANTS, SEEDS,
)


SOURCE = Path(__file__).resolve().parents[1]


def fixture(out):
    old, new = out / "old", out / "new"
    old.mkdir()
    new.mkdir()
    reference = out / "reference.json"
    task = dict(dataset="mnist", model="linear", clients=20, attack_num=9,
                batch_size=10, data_ceil=10000, test_ceil=1000, epochs=1000)
    reference.write_text(json.dumps(dict(config=task)), encoding="utf-8")
    partition = dict(client_indices=[list(range(64 * i, 64 * (i + 1))) for i in range(4)])
    partition_bytes = json.dumps(partition).encode("utf-8")
    for directory in (old, new):
        (directory / "client_partition.json").write_bytes(partition_bytes)
    protocol = dict(
        experiment="fixed_original_main_component_ablation_v1", smoke=True,
        shared_setting=dict(FIXED_SETTING), tune_budget=0, tuning_budget_per_variant=0,
        original_main_config=expected_original_config(10, 1), final_seeds=list(SEEDS),
        dataset="MNIST", model="linear", aggregator="CWTM", attack="compressed_increment_IPM",
        attack_strength=0.1, clients=4, attack_num=1, batch_size=10,
        training_pool_size=256, test_size=128, final_rounds=3, diagnostic_every=1,
        final_diagnostic_rounds=[0, 1, 2, 3], partition_seed=42,
        partition_file="client_partition.json", final_partition_sha256=payload_digest(partition),
        final_samples_per_client=[64] * 4, historical_partition_recovered=False,
        historical_hyperparameters_recorded=False, honest_initialization_all_clients=True,
        L1_includes_bias=True, mapping_step=0.01, near_zero_threshold=1e-5,
        reference_task_file=str(reference), reference_task_config=task,
        source_sha256={},
    )
    values = dict(train_ce=1.0, l1_norm=2.0, l1_penalty=0.0002, train_objective=1.0002,
                  test_accuracy=0.5, test_ce=1.0, exact_zero_count=0, near_zero_count=0,
                  parameter_count=7850, l2_norm=1.0)
    old_runs = {}
    for seed in SEEDS:
        group = old_runs[str(seed)] = {}
        for variant in VARIANTS:
            run = group[variant] = dict(
                status="complete", seed=seed, variant=variant,
                initialization_sha256=str(seed), setting=dict(FIXED_SETTING),
                metrics=[dict(values)], grad_diagnostics=[dict(round=0, estimator_mse=0.001)],
            )
            for key in ARTIFACT_KEYS:
                name = "{}_{}_{}.bin".format(seed, variant, key)
                run[key] = name
                content = name.encode("utf-8")
                (old / name).write_bytes(content)
                (new / name).write_bytes(content)
    source = dict(status="complete", protocol=protocol,
                  variants={key: key for key in VARIANTS}, final_runs=old_runs)
    source_path = old / "original_main_results.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    report_path = old / "validation_report.json"
    report_path.write_text(json.dumps(dict(status="passed", failure_count=0,
                                         input_sha256=sha256(source_path))), encoding="utf-8")
    results = copy.deepcopy(source)
    results["protocol"].update(
        experiment=EXPERIMENT, momentum_convention=MOMENTUM_CONVENTION,
        momentum_formula=MOMENTUM_FORMULA, polyak_history_weight=0.1,
        polyak_fresh_gradient_weight=0.9, retrained_variants=["polyak"],
        reused_variants=list(REUSED_VARIANTS), source_results_path=str(source_path),
        source_results_sha256=sha256(source_path),
        source_validation_report_sha256=sha256(report_path),
    )
    results["protected_files"] = {str(path): sha256(path) for path in (source_path, report_path)}
    manifest = results["reused_file_manifest"] = {}
    for seed in SEEDS:
        for variant in VARIANTS:
            run = results["final_runs"][str(seed)][variant]
            if variant == "polyak":
                run["origin"] = "new_training"
                continue
            run.update(origin="reused_verified", source_run_manifest=str(source_path),
                       source_run_seed=seed, source_run_variant=variant)
            artifacts = run["reused_artifacts"] = {}
            for key in ARTIFACT_KEYS:
                entry = dict(source_path=str(old / run[key]), sha256=sha256(old / run[key]))
                artifacts[key] = entry
                manifest[run[key]] = entry
    path = new / "sgdm_polyak_results.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    return SGDMPolyakVerifier(path)


class SGDMPolyakProtocolTests(unittest.TestCase):
    def test_exact_copied_controls_and_source_pairing_are_accepted(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            original = copy.deepcopy(verifier.protocol)
            verifier.verify_protocol_and_split()
            verifier.verify_pairing()
            verifier.verify_provenance()
            self.assertEqual(verifier.protocol, original)
            self.assertEqual(verifier.failure_count, 0, verifier.failures)
            self.assertEqual(verifier.counts["new_training_runs"], 5)
            self.assertEqual(verifier.counts["reused_verified_runs"], 15)
            self.assertEqual(verifier.counts["reused_artifact_files"], 90)

    def test_wrong_beta_semantics_and_retuning_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.protocol["momentum_convention"] = "normalized_ema_fresh_beta"
            verifier.protocol["polyak_history_weight"] = 0.9
            verifier.protocol["polyak_fresh_gradient_weight"] = 0.1
            verifier.protocol["shared_setting"]["gamma"] = 0.03
            verifier.protocol["tune_budget"] = 1
            verifier.verify_protocol_and_split()
            self.assertGreaterEqual(verifier.failure_count, 5)

    def test_changed_control_bytes_metadata_and_unpaired_new_run_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            control = verifier.results["final_runs"]["42"]["full"]
            control["metrics"][0]["train_objective"] = 99
            verifier.path(control["csv_log"]).write_bytes(b"altered")
            polyak = verifier.results["final_runs"]["43"]["polyak"]
            polyak["initialization_sha256"] = "unpaired"
            polyak["origin"] = "reused_verified"
            verifier.verify_provenance()
            self.assertGreaterEqual(verifier.failure_count, 4)

    def test_changed_partition_bytes_and_missing_copy_certificate_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            partition = verifier.path(verifier.protocol["partition_file"])
            partition.write_text(partition.read_text() + "\n", encoding="utf-8")
            verifier.results["reused_file_manifest"].pop(next(iter(verifier.results["reused_file_manifest"])))
            verifier.verify_provenance()
            self.assertGreaterEqual(verifier.failure_count, 2)

    def test_source_report_must_certify_exact_source_manifest(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.protocol["source_results_sha256"] = "not-the-certified-file"
            verifier.verify_provenance()
            self.assertGreaterEqual(verifier.failure_count, 2)


if __name__ == "__main__":
    unittest.main()

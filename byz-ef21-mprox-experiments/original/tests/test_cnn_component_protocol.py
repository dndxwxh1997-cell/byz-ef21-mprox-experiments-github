"""Protocol/reader regressions for the new CNN experiment, without training."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from verify_cnn_component_ablation import (
    CNNComponentVerifier, EXPERIMENT, VARIANTS, SEEDS, PARAMETER_COUNT, schedule,
)
from verify_component_original_main import FIXED_SETTING, expected_original_config
from verify_component_pilot import payload_digest


SOURCE = Path(__file__).resolve().parents[1]


def fixture(out):
    partition = dict(client_indices=[list(range(64 * i, 64 * (i + 1))) for i in range(4)])
    (out / "partition.json").write_text(json.dumps(partition), encoding="utf-8")
    task = dict(dataset="mnist", model="cnn", clients=20, attack_num=9,
                batch_size=10, data_ceil=10000, test_ceil=1000, epochs=1000)
    reference = out / "reference.json"
    reference.write_text(json.dumps(dict(config=task)), encoding="utf-8")
    protocol = dict(
        experiment=EXPERIMENT, smoke=True, shared_setting=dict(FIXED_SETTING),
        tune_budget=0, tuning_budget_per_variant=0,
        original_main_config=expected_original_config(10, 1), final_seeds=list(SEEDS),
        momentum_convention="original_sgdm_history_beta",
        momentum_formula="v_new = beta * v_old + (1 - beta) * grad_next",
        polyak_history_weight=0.1, polyak_fresh_gradient_weight=0.9,
        no_ef21_protocol=dict(ef21_enabled=False, compression_input="v_new",
                             server_message_update="server_g_vec = attacked_c_i; overwrite, never accumulate"),
        dataset="MNIST", model="cnn", aggregator="CWTM", attack="compressed_message_IPM",
        attack_strength=0.1, clients=4, attack_num=1, batch_size=10,
        training_pool_size=256, test_size=128, final_rounds=3, diagnostic_every=1,
        final_diagnostic_rounds=[0, 1, 2, 3], evaluation_rounds=[0, 1, 2, 3], partition_seed=42,
        partition_file="partition.json", final_partition_sha256=payload_digest(partition),
        final_samples_per_client=[64] * 4, historical_partition_recovered=False,
        historical_hyperparameters_recorded=False, honest_initialization_all_clients=True,
        L1_includes_bias=True, mapping_step=0.01, near_zero_threshold=1e-5,
        reference_task_file=str(reference), reference_task_config=task,
    )
    values = dict(train_ce=1.0, l1_norm=2.0, l1_penalty=0.0002, train_objective=1.0002,
                  test_accuracy=0.5, test_ce=1.0, exact_zero_count=0, near_zero_count=0,
                  parameter_count=PARAMETER_COUNT, l2_norm=1.0)
    runs = {}
    for seed in SEEDS:
        group = runs[str(seed)] = {}
        for variant in VARIANTS:
            group[variant] = dict(
                status="complete", phase="final", seed=seed, variant=variant,
                initialization_sha256=str(seed), setting=dict(FIXED_SETTING),
                metrics=[dict(values, round=i) for i in range(4)],
                grad_diagnostics=[dict(round=0, estimator_mse=0.001,
                                       tracking_mse=0.01 if variant == "no_ef21" else 0.0)],
            )
    data = dict(status="complete", protocol=protocol,
                variants={variant: variant for variant in VARIANTS}, final_runs=runs)
    path = out / "cnn_component_results.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return CNNComponentVerifier(path)


def compression_fixture(verifier, variant):
    run = verifier.results["final_runs"]["42"][variant]
    d, k = PARAMETER_COUNT, int(0.1 * PARAMETER_COUNT)
    local = dict(
        dimension=d, selected_coordinate_budget=k, actual_nonzeros=3,
        gradient_evaluations_observed=1 if variant == "polyak" else 2,
        delta_squared_norm=2.0, compressed_squared_norm=1.5,
        compression_error_squared_norm=0.5, compression_error_ratio=0.25,
        ef21_tracking_squared_norm=0.5, ef21_tracking_norm=0.5 ** 0.5,
        ef21_tracking_mse_per_coordinate=0.5 / d,
    )
    for name in ("gradient_drift", "storm_correction", "storm_vs_polyak_delta"):
        local[name + "_norm"] = None if variant == "polyak" else 0.0
        local[name + "_squared_norm"] = None if variant == "polyak" else 0.0
    rows = [dict(local, round=t, client_index=i) for t in range(1, 4) for i in range(1, 4)]
    if variant == "no_ef21":
        for row in rows:
            row.update(ef21_enabled=False, compression_input_kind="storm_estimate")
    path = verifier.out / (variant + "_compression.csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    run["compression_client_log"] = path.name
    aggregate = dict(compression_delta_sq_sum=6.0, compression_error_sq_sum=1.5,
                     compression_relative_error=0.25, tracking_mse=0.5 / d,
                     gradient_drift_norm=None if variant == "polyak" else 0.0,
                     storm_vs_polyak_delta_norm=None if variant == "polyak" else 0.0)
    observations = {t: dict(aggregate, round=t, update_seconds=0.1) for t in range(1, 4)}
    metrics = {0: dict(parameter_count=d), 3: dict(aggregate, parameter_count=d)}
    return run, metrics, observations, path


class CNNComponentProtocolTests(unittest.TestCase):
    def test_fixed_cnn_protocol_and_paired_initial_models_are_accepted(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            before = copy.deepcopy(verifier.protocol)
            verifier.verify_protocol_and_split()
            verifier.verify_pairing()
            self.assertEqual(verifier.protocol, before)
            self.assertEqual(verifier.failure_count, 0, verifier.failures)

    def test_formal_schedule_evaluates_every_ten_rounds_and_diagnoses_every_hundred(self):
        self.assertEqual(schedule(1000, 10), list(range(0, 1001, 10)))
        self.assertEqual(schedule(1000, 100), list(range(0, 1001, 100)))
        self.assertEqual(schedule(3, 1), [0, 1, 2, 3])

    def test_linear_task_random_compressor_retuning_and_missing_evaluations_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.protocol["model"] = "linear"
            verifier.results["variants"]["random_contractive"] = verifier.results["variants"].pop("no_ef21")
            verifier.protocol["shared_setting"]["gamma"] = 0.03
            verifier.protocol["tune_budget"] = 1
            verifier.protocol["evaluation_rounds"] = [0, 3]
            verifier.verify_protocol_and_split()
            self.assertGreaterEqual(verifier.failure_count, 6)

    def test_no_ef21_initial_tracking_is_allowed_to_differ_but_models_must_pair(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.verify_pairing()
            self.assertEqual(verifier.failure_count, 0, verifier.failures)
            verifier.results["final_runs"]["42"]["no_ef21"]["initialization_sha256"] = "different"
            verifier.verify_pairing()
            self.assertGreater(verifier.failure_count, 0)

    def test_no_ef21_must_still_pair_the_initial_storm_estimator(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.results["final_runs"]["42"]["no_ef21"]["grad_diagnostics"][0]["estimator_mse"] = 0.1
            verifier.verify_pairing()
            self.assertTrue(any("exact-gradient/estimator pairing" in failure for failure in verifier.failures))

    def test_compression_reader_handles_sparse_full_evaluations_using_every_round_log(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            for variant in VARIANTS:
                run, metrics, observations, path = compression_fixture(verifier, variant)
                verifier.verify_compression(run, metrics, 3, variant, observations)
            self.assertEqual(verifier.failure_count, 0, verifier.failures)
            self.assertEqual(verifier.counts["compression_client_rows"], 36)

    def test_no_ef21_direct_message_residual_identity_is_checked(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            run, metrics, observations, path = compression_fixture(verifier, "no_ef21")
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            rows[0]["ef21_tracking_squared_norm"] = "0.6"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            verifier.verify_compression(run, metrics, 3, "no_ef21", observations)
            self.assertTrue(any("direct-message residual" in failure for failure in verifier.failures))

    def test_every_round_log_cannot_silently_omit_an_unplotted_round(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            run = verifier.results["final_runs"]["42"]["full"]
            path = verifier.out / "rounds.csv"
            path.write_text("round,update_seconds\n1,0.1\n3,0.1\n", encoding="utf-8")
            run["round_log"] = path.name
            verifier.round_rows(run, "fake")
            self.assertTrue(any("incomplete/duplicate round CSV" in failure for failure in verifier.failures))

    def test_artifacts_cannot_escape_new_results_directory(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            with self.assertRaises(ValueError):
                verifier.path("../an_old_result.csv")


if __name__ == "__main__":
    unittest.main()

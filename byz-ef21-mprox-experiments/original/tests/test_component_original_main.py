"""CPU/stdlib checks for fixed original-main verification and its summaries."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from verify_component_original_main import (
    OriginalMainVerifier, FIXED_SETTING, expected_original_config, SUMMARY_METRICS,
    VARIANTS, SEEDS,
)
from verify_component_pilot import payload_digest


SOURCE = Path(__file__).resolve().parents[1]


def fixture(out):
    reference = out / "reference.json"
    reference.write_text(json.dumps({"config": dict(dataset="mnist", model="linear", clients=20,
                                                   attack_num=9, batch_size=10, data_ceil=10000,
                                                   test_ceil=1000, epochs=1000)}))
    indices = [list(range(64 * i, 64 * (i + 1))) for i in range(4)]
    partition = dict(specification={"partition_seed": 42}, client_indices=indices)
    (out / "client_partition.json").write_text(json.dumps(partition))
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
        reference_task_file=str(reference), reference_task_config=json.loads(reference.read_text())["config"],
    )
    values = dict(train_ce=1.0, l1_norm=2.0, l1_penalty=0.0002, train_objective=1.0002,
                  test_accuracy=0.5, test_ce=1.0, exact_zero_count=0, near_zero_count=0,
                  parameter_count=7850, l2_norm=1.0)
    results = dict(status="complete", protocol=protocol, variants={key: key for key in VARIANTS},
                   final_runs={str(seed): {variant: dict(initialization_sha256=str(seed),
                                                       setting=dict(FIXED_SETTING), metrics=[dict(values)])
                                          for variant in VARIANTS} for seed in SEEDS})
    path = out / "original_main_results.json"
    path.write_text(json.dumps(results))
    return OriginalMainVerifier(path)


class OriginalMainVerificationTests(unittest.TestCase):
    def test_fixed_protocol_and_single_saved_partition_are_accepted(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.verify_protocol_and_split()
            verifier.verify_pairing()
            self.assertEqual(verifier.failure_count, 0, verifier.failures)

    def test_tuned_parameters_pilot_and_false_historical_claims_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.protocol["shared_setting"]["gamma"] = 0.03
            verifier.protocol["tune_budget"] = 1
            verifier.protocol["historical_partition_recovered"] = True
            verifier.results["selection"] = {}
            verifier.verify_protocol_and_split()
            self.assertGreaterEqual(verifier.failure_count, 4)

    def test_bad_lambda_original_config_and_unpaired_initialization_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            verifier.protocol["original_main_config"]["prox_lam"] = 1e-3
            verifier.results["final_runs"]["42"]["polyak"]["initialization_sha256"] = "wrong"
            verifier.verify_protocol_and_split()
            verifier.verify_pairing()
            self.assertGreaterEqual(verifier.failure_count, 2)

    def test_summary_keeps_twenty_endpoints_and_sample_sd_of_paired_differences(self):
        with tempfile.TemporaryDirectory(dir=str(SOURCE / "tests")) as temporary:
            verifier = fixture(Path(temporary))
            for variant_index, variant in enumerate(VARIANTS):
                for i, seed in enumerate(SEEDS, 1):
                    verifier.final_values[variant][seed] = {metric: float(i + variant_index) for metric in SUMMARY_METRICS}
            verifier.write_summaries()
            with (verifier.out / "verified_final_endpoints.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 20)
            with (verifier.out / "final_summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(float(rows[0]["train_objective_mean"]), 3.0)
            self.assertAlmostEqual(float(rows[0]["train_objective_sd"]), 2.5 ** 0.5)
            with (verifier.out / "paired_final_summary.csv").open(newline="") as stream:
                pairs = list(csv.DictReader(stream))
            self.assertEqual(len(pairs), 3)
            self.assertAlmostEqual(float(pairs[0]["train_objective_mean_difference"]), 1.0)
            self.assertAlmostEqual(float(pairs[0]["train_objective_sd_difference"]), 0.0)
            with self.assertRaises(FileExistsError):
                verifier.write_summaries()


if __name__ == "__main__":
    unittest.main()

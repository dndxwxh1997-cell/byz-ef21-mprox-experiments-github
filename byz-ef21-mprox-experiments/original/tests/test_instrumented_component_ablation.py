"""CPU checks that mechanism observations leave every component update intact."""

import copy
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import params_to_vec
from framework.federated.component_ablation import ComponentAblation
from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation


VARIANTS = ("full", "polyak", "subgradient", "random_contractive")


def fixtures():
    features = torch.arange(48, dtype=torch.float32).reshape(24, 2) / 20.0
    labels = torch.arange(24) % 2
    datasets = [TensorDataset(features + 0.02 * client, labels) for client in range(4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = nn.Linear(2, 2)
    return datasets, model


def make_algorithm(variant, instrumented, overrides=None):
    datasets, model = fixtures()
    config = {
        "variant": variant, "gamma": 0.03, "beta": 0.1,
        "batch_size": 4, "data_seed": 31, "compression_seed": 701,
        "prox_type": "l1", "prox_lam": 1e-3, "compress_ratio": 0.5,
        "robust_agg": "cwtm", "assumed_byz": 1,
        "attack_num": 1, "byzantine_attack": True, "attack_type": "ipm",
    }
    config.update(overrides or {})
    cls = InstrumentedComponentAblation if instrumented else ComponentAblation
    return cls(
        epoch_num=2, client_num=4, client_dataset_list=datasets,
        test_dataset=datasets[0], model=copy.deepcopy(model),
        device=torch.device("cpu"), config=config,
    )


def one_round(learner, t):
    learner.server_dispatch(t)
    for i in range(learner.client_num):
        learner.client_update(i, t)
    for i in range(learner.client_num):
        learner.client_upload(i, t)
    learner.server_aggregate(t)


def squared_norm(vector):
    return vector.double().square().sum().item()


class InstrumentationEquivalenceTests(unittest.TestCase):
    def test_all_variants_preserve_two_round_states_batches_and_rng(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                baseline = make_algorithm(variant, False)
                observed = make_algorithm(variant, True)
                for t in range(2):
                    observed.start_round_diagnostics(t)
                    state = torch.random.get_rng_state().clone()
                    one_round(baseline, t)
                    one_round(observed, t)
                    self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                    torch.testing.assert_close(
                        params_to_vec(baseline.server_config["model"]),
                        params_to_vec(observed.server_config["model"]), rtol=0, atol=0,
                    )
                    for left, right in zip(baseline.client_config_list, observed.client_config_list):
                        for field in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                            torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
                        self.assertTrue(torch.equal(left["loader"].generator.get_state(), right["loader"].generator.get_state()))
                    for left, right in zip(baseline.compression_generators, observed.compression_generators):
                        self.assertTrue(torch.equal(left.get_state(), right.get_state()))
                    observations = observed.round_compression_diagnostics()
                    self.assertEqual(observations["round"], t)
                    self.assertEqual([item["client_index"] for item in observations["clients"]], [1, 2, 3])
                    self.assertEqual(observations["aggregate"]["n_clients"], 3)
                self.assertEqual(baseline.record_data, observed.record_data)

    def test_compression_and_ef21_statistics_equal_manual_measurements(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                learner = make_algorithm(variant, True)
                learner.start_round_diagnostics(0)
                learner.server_dispatch(0)
                old = {i: client["g_vec"].clone() for i, client in enumerate(learner.client_config_list)}
                for i in range(learner.client_num):
                    learner.client_update(i, 0)
                report = learner.round_compression_diagnostics()
                delta_total, error_total, ratios = 0.0, 0.0, []
                for item in report["clients"]:
                    client = learner.client_config_list[item["client_index"]]
                    delta = client["v_vec"] - old[item["client_index"]]
                    error = client["c_vec"] - delta
                    tracking = client["g_vec"] - client["v_vec"]
                    delta_squared, error_squared = squared_norm(delta), squared_norm(error)
                    self.assertAlmostEqual(item["delta_squared_norm"], delta_squared, places=14)
                    self.assertAlmostEqual(item["compression_error_squared_norm"], error_squared, places=14)
                    self.assertAlmostEqual(item["compression_error_ratio"], error_squared / delta_squared, places=14)
                    self.assertAlmostEqual(item["ef21_tracking_squared_norm"], squared_norm(tracking), places=14)
                    self.assertAlmostEqual(item["ef21_tracking_mse_per_coordinate"], squared_norm(tracking) / delta.numel(), places=14)
                    self.assertEqual(item["gradient_evaluations_observed"], 1 if variant == "polyak" else 2)
                    self.assertEqual(item["actual_nonzeros"], int(torch.count_nonzero(client["c_vec"])))
                    delta_total += delta_squared
                    error_total += error_squared
                    ratios.append(error_squared / delta_squared)
                self.assertAlmostEqual(report["aggregate"]["compression_error_ratio_micro"], error_total / delta_total, places=14)
                self.assertAlmostEqual(report["aggregate"]["compression_error_ratio_mean"], sum(ratios) / len(ratios), places=14)

    def test_storm_corrections_use_existing_gradients_and_polyak_reports_null(self):
        learner = make_algorithm("full", True)
        learner.start_round_diagnostics(0)
        learner.server_dispatch(0)
        i = 1
        old_v = learner.client_config_list[i]["v_vec"].clone()
        captured = []
        inherited = learner._stoch_grad

        def capture(model, batch):
            gradient, loss = inherited(model, batch)
            captured.append(gradient.detach().clone())
            return gradient, loss

        learner._stoch_grad = capture
        learner.client_update(i, 0)
        self.assertEqual(len(captured), 2)
        item = learner.round_compression_diagnostics()["clients"][0]
        correction = 0.9 * (old_v - captured[0])
        drift = captured[1] - captured[0]
        self.assertAlmostEqual(item["storm_correction_squared_norm"], squared_norm(correction), places=14)
        self.assertAlmostEqual(item["gradient_drift_squared_norm"], squared_norm(drift), places=14)
        self.assertAlmostEqual(item["storm_vs_polyak_delta_squared_norm"], squared_norm(0.9 * drift), places=14)

        polyak = make_algorithm("polyak", True)
        polyak.start_round_diagnostics(0)
        polyak.server_dispatch(0)
        polyak.client_update(1, 0)
        item = polyak.round_compression_diagnostics()["clients"][0]
        for name in ("storm_correction_squared_norm", "gradient_drift_squared_norm", "storm_vs_polyak_delta_squared_norm"):
            self.assertIsNone(item[name])

    def test_zero_delta_ratios_are_null_and_round_reset_is_pure(self):
        learner = make_algorithm("full", True)
        learner.start_round_diagnostics(4)
        client = learner.client_config_list[1]
        value = client["v_vec"].clone()
        client["g_vec"] = value.clone()
        client["c_vec"] = torch.zeros_like(value)
        learner._observe_client(1, 4, value, value, [value, value])
        report = learner.round_compression_diagnostics()
        self.assertIsNone(report["clients"][0]["compression_error_ratio"])
        self.assertIsNone(report["aggregate"]["compression_error_ratio_mean"])
        self.assertIsNone(report["aggregate"]["compression_error_ratio_micro"])
        self.assertEqual(report["aggregate"]["n_zero_delta_clients"], 1)
        # Reports are copies; callers cannot modify the stored measurements.
        report["clients"][0]["client_index"] = 999
        self.assertEqual(learner.round_compression_diagnostics()["clients"][0]["client_index"], 1)
        before = torch.random.get_rng_state().clone()
        learner.start_round_diagnostics(5)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        report = learner.round_compression_diagnostics()
        self.assertEqual(report["round"], 5)
        self.assertEqual(report["clients"], [])
        self.assertEqual(report["aggregate"]["n_clients"], 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

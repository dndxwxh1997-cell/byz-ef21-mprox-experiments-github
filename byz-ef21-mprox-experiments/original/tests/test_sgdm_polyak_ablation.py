"""Tiny CPU checks for isolated reuse of the original SGDM momentum formula."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import params_to_vec, prox_operator
from framework.federated.ByzEF21_SGDM import ByzEF21_SGDM
from framework.federated.component_ablation import ComponentAblation
from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation
from framework.federated.sgdm_polyak_ablation import (
    OriginalSGDMPolyakAblation,
    run_one_sgdm_polyak,
    use_original_sgdm_polyak,
)


def make_learner(cls, variant="polyak"):
    features = torch.arange(48, dtype=torch.float32).reshape(24, 2) / 20.0
    labels = torch.arange(24) % 2
    datasets = [TensorDataset(features + 0.02 * client, labels) for client in range(4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = nn.Linear(2, 2)
    return cls(
        epoch_num=2, client_num=4, client_dataset_list=datasets,
        test_dataset=datasets[0], model=copy.deepcopy(model), device=torch.device("cpu"),
        config={
            "variant": variant, "gamma": 0.01, "beta": 0.1,
            "batch_size": 4, "data_seed": 31, "compression_seed": 701,
            "prox_type": "l1", "prox_lam": 1e-4, "compress_ratio": 0.5,
            "robust_agg": "cwtm", "assumed_byz": 1,
            "attack_num": 1, "byzantine_attack": True, "attack_type": "ipm",
        },
    )


def finish_round(learner, t, original_sgdm=False):
    learner.server_dispatch(t)
    for i in range(learner.client_num):
        if original_sgdm:
            ByzEF21_SGDM.client_update(learner, i, t)
        else:
            learner.client_update(i, t)
    for i in range(learner.client_num):
        learner.client_upload(i, t)
    learner.server_aggregate(t)


class OriginalSGDMPolyakTests(unittest.TestCase):
    def assert_same_training_state(self, left, right):
        torch.testing.assert_close(
            params_to_vec(left.server_config["model"]),
            params_to_vec(right.server_config["model"]), rtol=0, atol=0,
        )
        for a, b in zip(left.client_config_list, right.client_config_list):
            for field in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
            self.assertTrue(torch.equal(a["loader"].generator.get_state(), b["loader"].generator.get_state()))
        for a, b in zip(left.compression_generators, right.compression_generators):
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        self.assertEqual(left.record_data, right.record_data)

    def test_polyak_matches_original_sgdm_method_with_same_states_and_attack(self):
        actual = make_learner(OriginalSGDMPolyakAblation)
        reference = make_learner(ComponentAblation)
        for t in range(2):
            actual.start_round_diagnostics(t)
            rng = torch.random.get_rng_state().clone()
            finish_round(actual, t)
            finish_round(reference, t, original_sgdm=True)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assert_same_training_state(actual, reference)
            report = actual.round_compression_diagnostics()
            self.assertEqual(report["polyak_convention"]["retained_momentum_weight"], 0.1)
            self.assertEqual(report["polyak_convention"]["fresh_gradient_weight"], 0.9)
            for item in report["clients"]:
                self.assertEqual(item["gradient_evaluations_observed"], 1)
                self.assertIsNone(item["storm_vs_polyak_delta_squared_norm"])
        self.assertEqual(actual.config["beta"], 0.1)

    def test_explicit_formula_and_proximal_dispatch_are_preserved(self):
        learner = make_learner(OriginalSGDMPolyakAblation)
        x = params_to_vec(learner.server_config["model"]).clone()
        g_agg = learner._aggregate_F([
            client["server_g_vec"].clone() for client in learner.client_config_list
        ])
        expected_x = prox_operator(x - 0.01 * g_agg, 0.01, "l1", 1e-4)
        learner.start_round_diagnostics(0)
        learner.server_dispatch(0)
        torch.testing.assert_close(learner.server_config["x_next"], expected_x, rtol=0, atol=0)
        old_v = learner.client_config_list[1]["v_vec"].clone()
        captured = []
        inherited = learner._stoch_grad

        def capture(model, batch):
            gradient, loss = inherited(model, batch)
            captured.append(gradient.clone())
            return gradient, loss

        learner._stoch_grad = capture
        learner.client_update(1, 0)
        self.assertEqual(len(captured), 1)
        expected = 0.1 * old_v + 0.9 * captured[0]
        previous_convention = 0.9 * old_v + 0.1 * captured[0]
        torch.testing.assert_close(learner.client_config_list[1]["v_vec"], expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(expected, previous_convention))

    def test_other_three_variants_are_bitwise_unchanged_including_diagnostics(self):
        for variant in ("full", "subgradient", "random_contractive"):
            with self.subTest(variant=variant):
                actual = make_learner(OriginalSGDMPolyakAblation, variant)
                previous = make_learner(InstrumentedComponentAblation, variant)
                for t in range(2):
                    actual.start_round_diagnostics(t)
                    previous.start_round_diagnostics(t)
                    rng = torch.random.get_rng_state().clone()
                    finish_round(actual, t)
                    finish_round(previous, t)
                    self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                    self.assert_same_training_state(actual, previous)
                    self.assertEqual(actual.round_compression_diagnostics(), previous.round_compression_diagnostics())

    def test_injection_restores_class_on_success_failure_and_nested_contexts(self):
        import framework.federated.instrumented_component_ablation as shared
        previous = shared.InstrumentedComponentAblation
        with use_original_sgdm_polyak():
            self.assertIs(shared.InstrumentedComponentAblation, OriginalSGDMPolyakAblation)
            with use_original_sgdm_polyak():
                self.assertIs(shared.InstrumentedComponentAblation, OriginalSGDMPolyakAblation)
            self.assertIs(shared.InstrumentedComponentAblation, OriginalSGDMPolyakAblation)
        self.assertIs(shared.InstrumentedComponentAblation, previous)
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with use_original_sgdm_polyak():
                raise RuntimeError("deliberate")
        self.assertIs(shared.InstrumentedComponentAblation, previous)

    def test_run_wrapper_records_beta_without_complementing_it(self):
        import framework.federated.instrumented_component_ablation as shared
        previous = shared.InstrumentedComponentAblation

        def fake_run(*args, **kwargs):
            self.assertIs(shared.InstrumentedComponentAblation, OriginalSGDMPolyakAblation)
            return {"variant": "polyak", "setting": {"beta": 0.1}, "status": "complete"}

        with patch("train_component_pilot.run_one", side_effect=fake_run):
            result = run_one_sgdm_polyak()
        self.assertIs(shared.InstrumentedComponentAblation, previous)
        self.assertEqual(result["momentum_convention"]["beta"], 0.1)
        self.assertEqual(result["momentum_convention"]["retained_momentum_weight"], 0.1)
        self.assertEqual(result["momentum_convention"]["fresh_gradient_weight"], 0.9)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

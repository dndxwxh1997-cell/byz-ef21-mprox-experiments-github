"""Focused estimator and EF21 integration checks; no MNIST or training run.

Run from the source directory:
    python -m unittest discover -s tests -p test_momentum_ablation.py -v
"""

import copy
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import (
    ByzEF21MProx,
    params_to_vec,
    update_momentum_estimate,
)


MODES = ("storm", "heavy_ball", "none")


class RecordingMPROX(ByzEF21MProx):
    """Observe actual minibatches and gradient calls, including initialization."""

    def __init__(self, *args, **kwargs):
        self.sampled_batches = {}
        self.gradient_calls = []
        super().__init__(*args, **kwargs)

    def _next_batch(self, client_id):
        batch = super()._next_batch(client_id)
        snapshot = tuple(value.detach().clone() for value in batch)
        self.sampled_batches.setdefault(client_id, []).append(snapshot)
        return batch

    def _stoch_grad(self, model, batch):
        result = super()._stoch_grad(model, batch)
        self.gradient_calls.append({
            "parameters": params_to_vec(model).detach().clone(),
            "batch": tuple(value.detach().clone() for value in batch),
            "gradient": result[0].detach().clone(),
        })
        return result


def fixtures():
    features = torch.arange(24, dtype=torch.float32).reshape(12, 2) / 10
    labels = torch.arange(12) % 2
    datasets = [TensorDataset(features + offset, labels) for offset in (0.0, 0.03)]
    # A local RNG scope makes fixture construction independent of test order.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = nn.Linear(2, 2)
    return datasets, model


def make_algorithm(mode="storm", config_updates=None, datasets=None, model=None):
    if datasets is None or model is None:
        datasets, model = fixtures()
    config = {
        "momentum_type": mode,
        "beta": 0.25,
        "batch_size": 3,
        "data_seed": 1234,
        "gamma": 0.2,
        "prox_type": "l1",
        "prox_lam": 0.3,
        "compress_method": "topk",
        "compress_ratio": 0.5,
        "robust_agg": "mean",
        "byzantine_attack": False,
        "attack_num": 0,
    }
    config.update(config_updates or {})
    return RecordingMPROX(
        epoch_num=1, client_num=len(datasets), client_dataset_list=datasets,
        test_dataset=datasets[0], model=copy.deepcopy(model),
        device=torch.device("cpu"), config=config,
    )


class MomentumFormulaTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.tensor([2.0, -1.0, 4.0])
        self.new_grad = torch.tensor([1.0, 3.0, -2.0])
        self.old_grad = torch.tensor([-0.5, 2.0, 1.0])

    def estimate(self, mode, beta=0.25):
        return update_momentum_estimate(
            self.old, self.new_grad, beta, mode, self.old_grad,
        )

    def test_manual_vector_outputs(self):
        expected = {
            "storm": [2.875, 0.75, 0.25],
            "heavy_ball": [1.75, 0.0, 2.5],
            "none": [1.0, 3.0, -2.0],
        }
        for mode in MODES:
            with self.subTest(mode=mode):
                torch.testing.assert_close(self.estimate(mode), torch.tensor(expected[mode]))

    def test_storm_minus_heavy_ball_is_gradient_difference_correction(self):
        expected = 0.75 * (self.new_grad - self.old_grad)
        torch.testing.assert_close(self.estimate("storm") - self.estimate("heavy_ball"), expected)

    def test_beta_one_makes_all_modes_plain_gradient(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                torch.testing.assert_close(self.estimate(mode, 1.0), self.new_grad)

    def test_rejects_unknown_mode_invalid_beta_and_missing_storm_gradient(self):
        with self.assertRaisesRegex(ValueError, "Unknown momentum_type"):
            self.estimate("invalid")
        for mode in ("storm", "heavy_ball"):
            for beta in (0.0, -0.1, 1.01, float("nan")):
                with self.subTest(mode=mode, beta=beta):
                    with self.assertRaisesRegex(ValueError, "beta must"):
                        self.estimate(mode, beta)
        with self.assertRaisesRegex(ValueError, "STORM requires grad_old"):
            update_momentum_estimate(self.old, self.new_grad, 0.25, "storm")


class MomentumIntegrationTests(unittest.TestCase):
    def assert_batches_equal(self, left, right):
        for left_value, right_value in zip(left, right):
            torch.testing.assert_close(left_value, right_value, rtol=0, atol=0)

    def test_constructor_validates_enabled_momentum_and_allows_none_without_beta(self):
        with self.assertRaisesRegex(ValueError, "Unknown momentum_type"):
            make_algorithm("invalid")
        for mode in ("storm", "heavy_ball"):
            for beta in (0.0, -0.1, 1.01):
                with self.subTest(mode=mode, beta=beta):
                    with self.assertRaisesRegex(ValueError, "beta must"):
                        make_algorithm(mode, {"beta": beta})
        # No-momentum mode must not depend on the beta value at all.
        algorithm = make_algorithm("none", {"beta": None})
        algorithm.server_dispatch(0)
        algorithm.client_update(0, 0)
        self.assertEqual(len(algorithm.gradient_calls), algorithm.client_num + 1)

    def test_paired_initialization_and_minibatches_survive_rng_and_loader_restart(self):
        datasets, model = fixtures()
        algorithms = []
        for mode in MODES:
            torch.rand(31)  # Different unrelated global RNG use before each run.
            algorithms.append(make_algorithm(mode, datasets=datasets, model=model))
        reference = algorithms[0]
        initial_parameters = params_to_vec(reference.server_config["model"])
        for algorithm in algorithms:
            torch.testing.assert_close(params_to_vec(algorithm.server_config["model"]), initial_parameters)
            for client_id, client in enumerate(algorithm.client_config_list):
                self.assertEqual(len(algorithm.sampled_batches[client_id]), 1)
                self.assert_batches_equal(
                    algorithm.sampled_batches[client_id][0],
                    reference.sampled_batches[client_id][0],
                )
                for name in ("v_vec", "g_vec", "server_g_vec"):
                    torch.testing.assert_close(client[name], reference.client_config_list[client_id][name])
                self.assertNotEqual(client["g_vec"].data_ptr(), client["server_g_vec"].data_ptr())
                self.assertNotEqual(client["v_vec"].data_ptr(), client["g_vec"].data_ptr())

        # Eight batches including initialization = two complete local epochs.
        # This exercises iterator recreation without reseeding global RNG.
        for step in range(7):
            for algorithm in algorithms:
                torch.rand(17 + step)
                for client_id in range(algorithm.client_num):
                    algorithm._next_batch(client_id)
        for client_id in range(reference.client_num):
            for algorithm in algorithms[1:]:
                for expected, actual in zip(
                    reference.sampled_batches[client_id],
                    algorithm.sampled_batches[client_id],
                ):
                    self.assert_batches_equal(expected, actual)
            for epoch in range(2):
                seen = torch.cat([
                    batch[0][:, 0] for batch in
                    reference.sampled_batches[client_id][epoch * 4:(epoch + 1) * 4]
                ])
                expected = datasets[client_id].tensors[0][:, 0]
                torch.testing.assert_close(seen.sort().values, expected.sort().values)

    def test_real_client_updates_keep_prox_compression_and_server_state(self):
        datasets, model = fixtures()
        algorithms = [make_algorithm(mode, datasets=datasets, model=model) for mode in MODES]
        new_models = []
        for mode, algorithm in zip(MODES, algorithms):
            with self.subTest(mode=mode):
                initial_server_states = [client["server_g_vec"].clone() for client in algorithm.client_config_list]
                x_old = params_to_vec(algorithm.server_config["model"]).clone()
                preprox = x_old - 0.2 * torch.stack(initial_server_states).mean(0)
                expected_model = preprox.sign() * (preprox.abs() - 0.06).clamp_min(0)
                algorithm.server_dispatch(0)
                torch.testing.assert_close(algorithm.server_config["x_next"], expected_model)
                new_models.append(algorithm.server_config["x_next"].clone())
                algorithm.gradient_calls.clear()

                for client_id, client in enumerate(algorithm.client_config_list):
                    old_v = client["v_vec"].clone()
                    old_g = client["g_vec"].clone()
                    call_start = len(algorithm.gradient_calls)
                    algorithm.client_update(client_id, 0)
                    calls = algorithm.gradient_calls[call_start:]
                    self.assertEqual(len(calls), 2 if mode == "storm" else 1)
                    self.assertEqual(len(algorithm.sampled_batches[client_id]), 2)
                    grad_new = calls[-1]["gradient"]
                    torch.testing.assert_close(calls[-1]["parameters"], expected_model)
                    if mode == "storm":
                        self.assert_batches_equal(calls[0]["batch"], calls[1]["batch"])
                        torch.testing.assert_close(calls[0]["parameters"], x_old)
                        expected_v = grad_new + 0.75 * (old_v - calls[0]["gradient"])
                    elif mode == "heavy_ball":
                        expected_v = 0.75 * old_v + 0.25 * grad_new
                    else:
                        expected_v = grad_new
                    delta = expected_v - old_g
                    selected = delta.abs().topk(max(1, delta.numel() // 2)).indices
                    expected_c = torch.zeros_like(delta)
                    expected_c[selected] = delta[selected]
                    torch.testing.assert_close(client["v_vec"], expected_v)
                    torch.testing.assert_close(client["c_vec"], expected_c)
                    torch.testing.assert_close(client["g_vec"], old_g + expected_c)
                    # Client updates must not mutate the server's saved state.
                    torch.testing.assert_close(client["server_g_vec"], initial_server_states[client_id])

                for client_id in range(algorithm.client_num):
                    algorithm.client_upload(client_id, 0)
                algorithm.server_aggregate(0)
                torch.testing.assert_close(params_to_vec(algorithm.server_config["model"]), expected_model)
                for client_id, client in enumerate(algorithm.client_config_list):
                    torch.testing.assert_close(client["server_g_vec"], initial_server_states[client_id] + client["c_vec"])
                    torch.testing.assert_close(client["server_g_vec"], client["g_vec"])
        for new_model in new_models[1:]:
            torch.testing.assert_close(new_model, new_models[0])
        for client_id in range(len(datasets)):
            for algorithm in algorithms[1:]:
                self.assert_batches_equal(
                    algorithms[0].sampled_batches[client_id][-1],
                    algorithm.sampled_batches[client_id][-1],
                )


if __name__ == "__main__":
    unittest.main()

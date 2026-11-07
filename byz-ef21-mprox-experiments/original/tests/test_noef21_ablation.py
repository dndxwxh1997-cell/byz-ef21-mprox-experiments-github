"""Independent small CPU checks of direct Top-k STORM without EF21 state."""

import copy
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import params_to_vec, vec_to_params
from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation
from framework.federated.noef21_ablation import NoEF21Ablation, NO_EF21_PROTOCOL


def make_learner(cls=NoEF21Ablation):
    features = torch.arange(48, dtype=torch.float32).reshape(24, 2) / 13.0 - 1.0
    labels = torch.arange(24) % 2
    datasets = [TensorDataset(features + 0.07 * i, labels) for i in range(4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 2))
    return cls(
        epoch_num=3, client_num=4, client_dataset_list=datasets,
        test_dataset=datasets[0], model=copy.deepcopy(model), device=torch.device("cpu"),
        config={
            "variant": "no_ef21" if cls is NoEF21Ablation else "full",
            "gamma": 0.01, "beta": 0.1, "batch_size": 4,
            "data_seed": 61, "compression_seed": 701,
            "prox_type": "l1", "prox_lam": 1e-4, "compress_ratio": 0.5,
            "robust_agg": "cwtm", "assumed_byz": 1,
            "attack_num": 1, "byzantine_attack": True, "attack_type": "ipm",
        },
    )


def manual_topk(vector, ratio=0.5):
    k = max(1, int(vector.numel() * ratio))
    indices = torch.topk(vector.abs(), k, largest=True, sorted=False).indices
    result = torch.zeros_like(vector)
    result[indices] = vector[indices]
    return result


def direct_gradient(model, batch, vector):
    vec_to_params(model, vector)
    model.train()
    model.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(batch[0]), batch[1])
    loss.backward()
    gradient = torch.cat([parameter.grad.detach().reshape(-1) for parameter in model.parameters()])
    return gradient, loss.item()


def manual_reference_round(learner, t):
    """No calls to the tested dispatch/update/aggregation or momentum helper."""
    x_old = params_to_vec(learner.server_config["model"]).clone()
    messages = torch.stack([client["server_g_vec"] for client in learner.client_config_list])
    # Four clients, one value trimmed at each coordinate's two tails.
    aggregated = messages.sort(dim=0).values[1:-1].mean(dim=0)
    z = x_old - 0.01 * aggregated
    x_next = torch.sign(z) * torch.clamp(z.abs() - 0.01 * 1e-4, min=0.0)
    old_estimators, raw_messages = [], []
    for i, client in enumerate(learner.client_config_list):
        batch = learner._next_batch(i)
        old_gradient, _ = direct_gradient(client["model"], batch, x_old)
        new_gradient, loss = direct_gradient(client["model"], batch, x_next)
        old_v = client["v_vec"].clone()
        new_v = new_gradient + 0.9 * (old_v - old_gradient)
        compressed = manual_topk(new_v)
        old_estimators.append(old_v)
        raw_messages.append(compressed.clone())
        client["v_vec"] = new_v.clone()
        client["g_vec"] = compressed.clone()
        client["c_vec"] = compressed.clone()
        learner.record_data["epoch_train_loss"][t] += loss / learner.client_num
    # Existing IPM attack: -0.1 times the mean of honest uploaded messages.
    attacked = [message.clone() for message in raw_messages]
    attacked[0] = -0.1 * torch.stack(raw_messages[1:]).mean(dim=0)
    for client, message in zip(learner.client_config_list, attacked):
        client["server_g_vec"] = message.clone()
    vec_to_params(learner.server_config["model"], x_next)
    learner.server_config["x_history"].append(x_next.clone())
    return x_next, raw_messages


def finish_round(learner, t):
    learner.start_round_diagnostics(t)
    learner.server_dispatch(t)
    for i in range(learner.client_num):
        learner.client_update(i, t)
    for i in range(learner.client_num):
        learner.client_upload(i, t)
    learner.server_aggregate(t)


class NoEF21Tests(unittest.TestCase):
    def assert_training_equal(self, actual, expected):
        torch.testing.assert_close(
            params_to_vec(actual.server_config["model"]),
            params_to_vec(expected.server_config["model"]), rtol=0, atol=0,
        )
        for left, right in zip(actual.client_config_list, expected.client_config_list):
            for field in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
            self.assertTrue(torch.equal(left["loader"].generator.get_state(), right["loader"].generator.get_state()))
        self.assertEqual(actual.record_data, expected.record_data)

    def test_initial_model_estimator_batches_and_rng_are_paired(self):
        rng = torch.random.get_rng_state().clone()
        direct = make_learner()
        full = make_learner(InstrumentedComponentAblation)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(direct.variant, "no_ef21")
        self.assertEqual(direct.config["variant"], "no_ef21")
        self.assertEqual(direct.momentum_type, "storm")
        self.assertFalse(direct.ef21_enabled)
        self.assertFalse(direct.compression_generators)
        torch.testing.assert_close(
            params_to_vec(direct.server_config["model"]),
            params_to_vec(full.server_config["model"]), rtol=0, atol=0,
        )
        for compressed, original in zip(direct.client_config_list, full.client_config_list):
            torch.testing.assert_close(compressed["v_vec"], original["v_vec"], rtol=0, atol=0)
            expected = manual_topk(original["v_vec"])
            for field in ("g_vec", "server_g_vec", "c_vec"):
                torch.testing.assert_close(compressed[field], expected, rtol=0, atol=0)
            self.assertNotEqual(compressed["g_vec"].data_ptr(), compressed["server_g_vec"].data_ptr())
            self.assertTrue(torch.equal(compressed["loader"].generator.get_state(), original["loader"].generator.get_state()))
            batch_a = direct._next_batch(compressed["index"])
            batch_b = full._next_batch(original["index"])
            for a, b in zip(batch_a, batch_b):
                self.assertTrue(torch.equal(a, b))

    def test_three_rounds_match_independent_storm_topk_prox_cwtm_ipm_reference(self):
        actual = make_learner()
        expected = make_learner(InstrumentedComponentAblation)
        for client in expected.client_config_list:
            initial = manual_topk(client["v_vec"])
            client["g_vec"] = initial.clone()
            client["c_vec"] = initial.clone()
            client["server_g_vec"] = initial.clone()
        rng = torch.random.get_rng_state().clone()
        for t in range(3):
            _, messages = manual_reference_round(expected, t)
            finish_round(actual, t)
            self.assert_training_equal(actual, expected)
            torch.testing.assert_close(
                actual.client_config_list[0]["server_g_vec"],
                -0.1 * torch.stack(messages[1:]).mean(dim=0), rtol=0, atol=0,
            )
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(len(actual.server_config["x_history"]), 4)

    def test_two_storm_gradients_use_the_same_batch_and_ignore_local_g_state(self):
        actual, corrupted = make_learner(), make_learner()
        for client in corrupted.client_config_list:
            client["g_vec"].fill_(1e8)
        captured = []
        inherited = actual._stoch_grad

        def capture(model, batch):
            captured.append((id(batch), id(batch[0]), id(batch[1])))
            return inherited(model, batch)

        actual._stoch_grad = capture
        finish_round(actual, 0)
        finish_round(corrupted, 0)
        self.assert_training_equal(actual, corrupted)
        self.assertEqual(len(captured), 8)
        for i in range(4):
            self.assertEqual(captured[2 * i], captured[2 * i + 1])

    def test_server_replaces_every_message_and_does_not_corrupt_local_estimates(self):
        learner = make_learner()
        learner.server_dispatch(0)
        for i in range(learner.client_num):
            learner.client_update(i, 0)
            learner.client_upload(i, 0)
        local_c = [client["c_vec"].clone() for client in learner.client_config_list]
        local_g = [client["g_vec"].clone() for client in learner.client_config_list]
        for client in learner.client_config_list:
            client["server_g_vec"].fill_(1e8)
        learner.server_aggregate(0)
        expected = [message.clone() for message in local_c]
        expected[0] = -0.1 * torch.stack(local_c[1:]).mean(dim=0)
        for i, client in enumerate(learner.client_config_list):
            torch.testing.assert_close(client["server_g_vec"], expected[i], rtol=0, atol=0)
            torch.testing.assert_close(client["g_vec"], local_g[i], rtol=0, atol=0)
            torch.testing.assert_close(client["c_vec"], local_c[i], rtol=0, atol=0)

    def test_diagnostics_use_storm_estimate_as_compression_input(self):
        learner = make_learner()
        finish_round(learner, 0)
        report = learner.round_compression_diagnostics()
        self.assertEqual(report["no_ef21_protocol"], NO_EF21_PROTOCOL)
        self.assertIn("not EF21 tracking", report["definitions"]["ef21_tracking_squared_norm"])
        self.assertEqual(len(report["clients"]), 3)
        denominator = numerator = 0.0
        for observation in report["clients"]:
            client = learner.client_config_list[observation["client_index"]]
            v, c = client["v_vec"].double(), client["c_vec"].double()
            # Production computes the float32 residual before float64 norm.
            residual = (client["c_vec"] - client["v_vec"]).double()
            squared, error = v.square().sum().item(), residual.square().sum().item()
            self.assertEqual(observation["gradient_evaluations_observed"], 2)
            self.assertEqual(observation["delta_squared_norm"], squared)
            self.assertEqual(observation["compression_error_squared_norm"], error)
            self.assertEqual(observation["direct_compression_residual_mse_per_coordinate"], error / v.numel())
            self.assertEqual(observation["ef21_tracking_squared_norm"], error)
            self.assertFalse(observation["ef21_enabled"])
            self.assertLessEqual(observation["actual_nonzeros"], learner.compressor_metadata["k"])
            denominator += squared
            numerator += error
        self.assertEqual(report["aggregate"]["compression_error_ratio_micro"], numerator / denominator)

    def test_no_global_class_substitution_or_acceptance_of_wrong_branch(self):
        import framework.federated.instrumented_component_ablation as shared
        original = shared.InstrumentedComponentAblation
        make_learner()
        self.assertIs(shared.InstrumentedComponentAblation, original)
        with self.assertRaisesRegex(ValueError, "only implements"):
            NoEF21Ablation(config={"variant": "full"})
        with self.assertRaisesRegex(ValueError, "explicit keyword config"):
            NoEF21Ablation()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

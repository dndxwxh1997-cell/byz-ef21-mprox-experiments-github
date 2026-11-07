"""Read-only full-gradient and sparsity checks on small CPU tensors."""

import copy
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from component_pilot_metrics import measure_gradient_diagnostics, parameter_sparsity


def gradient(model, features, labels):
    probe = copy.deepcopy(model).eval()
    probe.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(probe(features), labels).backward()
    return torch.cat([parameter.grad.reshape(-1) for parameter in probe.parameters()]).detach()


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = nn.Linear(2, 2).double()
    features = torch.tensor([[0., 0.], [1., -1.], [0.5, 0.3], [-0.4, 0.8]], dtype=torch.float64)
    labels = torch.tensor([0, 1, 0, 1])
    data = {0: (features[3:], labels[3:]), 1: (features[:3], labels[:3]), 2: (features[1:], labels[1:])}
    # Make honest client sizes genuinely unequal.
    data[2] = (features[1:3], labels[1:3])
    gradients = {i: gradient(model, *data[i]) for i in (1, 2)}
    states = []
    for i in range(3):
        generator = torch.Generator().manual_seed(400 + i)
        loader = DataLoader(TensorDataset(*data[i]), batch_size=1, shuffle=True, generator=generator)
        exact = gradients.get(i, torch.zeros(6, dtype=torch.float64))
        estimate = exact + i
        states.append({"v_vec": estimate, "g_vec": estimate + i / 2, "loader": loader, "loader_iter": iter(loader)})
    learner = SimpleNamespace(server_config={"model": model}, config={"attack_num": 1}, client_num=3, client_config_list=states)
    return learner, data, gradients


class PilotMetricTests(unittest.TestCase):
    def test_full_local_gradient_mses_and_mapping_match_unequal_client_manual_values(self):
        learner, data, gradients = fixture()
        values = measure_gradient_diagnostics(learner, data, 0.3, torch, batch_size=1, mapping_step=0.02)
        # State errors are +1 and +2 on every coordinate; tracking errors +.5 and +1.
        self.assertAlmostEqual(values["estimator_mse"], 2.5, places=12)
        self.assertAlmostEqual(values["tracking_mse"], 0.625, places=12)
        self.assertEqual(values["client_count"], 2)
        self.assertEqual(values["dimension"], 6)
        self.assertEqual([item["sample_count"] for item in values["clients"]], [3, 2])
        mean_gradient = (gradients[1] + gradients[2]) / 2
        vector = torch.cat([p.detach().reshape(-1) for p in learner.server_config["model"].parameters()])
        before = vector - 0.02 * mean_gradient
        after = before.sign() * (before.abs() - 0.02 * 0.3).clamp_min(0)
        mapping_sq = ((vector - after) / 0.02).square().sum().item()
        self.assertAlmostEqual(values["true_grad_mean_norm"], mean_gradient.norm().item(), places=12)
        self.assertAlmostEqual(values["prox_gradient_mapping_sq"], mapping_sq, places=12)
        # L1 must affect the mapping, never the smooth estimator MSE.
        other = measure_gradient_diagnostics(learner, data, 0.0, torch, batch_size=8, mapping_step=0.02)
        self.assertAlmostEqual(other["estimator_mse"], values["estimator_mse"], places=12)
        self.assertNotAlmostEqual(other["prox_gradient_mapping_sq"], values["prox_gradient_mapping_sq"], places=8)

    def test_sparsity_counts_weights_and_bias_and_includes_exact_in_near_zeros(self):
        model = nn.Linear(2, 2).double()
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0., 1e-6], [-2e-5, 1.]], dtype=torch.float64))
            model.bias.copy_(torch.tensor([0., -2.], dtype=torch.float64))
        values = parameter_sparsity(model, torch, near_zero_threshold=1e-5)
        self.assertEqual(values["parameter_count"], 6)
        self.assertEqual(values["exact_zero_count"], 2)
        self.assertEqual(values["near_zero_count"], 3)
        self.assertAlmostEqual(values["exact_zero_fraction"], 1 / 3)
        self.assertAlmostEqual(values["near_zero_fraction"], 1 / 2)
        self.assertAlmostEqual(values["l1_norm"], 3.000021, places=12)

    def test_original_parameters_gradients_mode_rng_and_loaders_are_preserved(self):
        learner, data, _ = fixture()
        model = learner.server_config["model"]
        model.train()
        for index, parameter in enumerate(model.parameters()):
            parameter.grad = torch.full_like(parameter, index + 0.25)
        parameters = [p.detach().clone() for p in model.parameters()]
        gradients = [p.grad.clone() for p in model.parameters()]
        states = [{key: client[key].clone() for key in ("v_vec", "g_vec")} for client in learner.client_config_list]
        loader_states = [client["loader"].generator.get_state().clone() for client in learner.client_config_list]
        rng = torch.random.get_rng_state().clone()
        measure_gradient_diagnostics(learner, data, 0.1, torch, batch_size=2)
        parameter_sparsity(model, torch)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        for parameter, before, old_gradient in zip(model.parameters(), parameters, gradients):
            torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, old_gradient, rtol=0, atol=0)
        for client, old_state, old_loader in zip(learner.client_config_list, states, loader_states):
            self.assertTrue(torch.equal(client["loader"].generator.get_state(), old_loader))
            for key in old_state:
                torch.testing.assert_close(client[key], old_state[key], rtol=0, atol=0)

    def test_probe_forward_rng_is_restored_even_for_random_eval_forward(self):
        learner, data, _ = fixture()

        class RandomEvalLinear(nn.Linear):
            def forward(self, value):
                return super().forward(value) + torch.rand((), dtype=value.dtype) * 0.001

        original = learner.server_config["model"]
        probe_source = RandomEvalLinear(2, 2).double()
        probe_source.load_state_dict(original.state_dict())
        learner.server_config["model"] = probe_source
        before = torch.random.get_rng_state().clone()
        measure_gradient_diagnostics(learner, data, 0.1, torch, batch_size=2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

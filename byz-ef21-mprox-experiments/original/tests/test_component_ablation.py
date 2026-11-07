"""Controlled component checks on tiny tensors; never downloads or trains MNIST."""

import copy
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import params_to_vec, vec_to_params
from framework.federated.component_ablation import (
    ComponentAblation,
    compressor_spec,
    contractive_random_k,
)
from train_comparison import ByzEF21MProx_Ext
from train_component_ablation import evaluate_metrics, honest_objective_data


VARIANTS = ("full", "polyak", "subgradient", "random_contractive")


class ObservedComponent(ComponentAblation):
    def __init__(self, *args, **kwargs):
        self.batches = {}
        self.gradients = []
        super().__init__(*args, **kwargs)

    def _next_batch(self, client_id):
        batch = super()._next_batch(client_id)
        self.batches.setdefault(client_id, []).append(
            tuple(item.detach().clone() for item in batch))
        return batch

    def _stoch_grad(self, model, batch):
        gradient, loss = super()._stoch_grad(model, batch)
        self.gradients.append({
            "parameters": params_to_vec(model).detach().clone(),
            "batch": tuple(item.detach().clone() for item in batch),
            "gradient": gradient.detach().clone(),
        })
        return gradient, loss


def fixtures():
    data = torch.arange(24, dtype=torch.float32).reshape(12, 2) / 10
    labels = torch.arange(12) % 2
    datasets = [TensorDataset(data + offset, labels) for offset in (0.0, 0.03)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = nn.Linear(2, 2)
    return datasets, model


def config_for(variant, updates=None):
    config = {
        "variant": variant,
        "beta": 0.25,
        "batch_size": 3,
        "data_seed": 1234,
        "gamma": 0.2,
        "prox_type": "l1",
        "prox_lam": 0.3,
        "compress_ratio": 0.5,
        "robust_agg": "mean",
        "byzantine_attack": False,
        "attack_num": 0,
    }
    config.update(updates or {})
    return config


def make_algorithm(variant="full", updates=None, datasets=None, model=None):
    if datasets is None or model is None:
        datasets, model = fixtures()
    return ObservedComponent(
        epoch_num=2, client_num=len(datasets), client_dataset_list=datasets,
        test_dataset=datasets[0], model=copy.deepcopy(model),
        device=torch.device("cpu"), config=config_for(variant, updates),
    )


def one_round(algorithm, round_id):
    algorithm.server_dispatch(round_id)
    for client_id in range(algorithm.client_num):
        algorithm.client_update(client_id, round_id)
    for client_id in range(algorithm.client_num):
        algorithm.client_upload(client_id, round_id)
    algorithm.server_aggregate(round_id)


class ContractiveRandomKTests(unittest.TestCase):
    def test_exact_coordinate_budget_without_unbiased_rescaling(self):
        vector = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0])
        generator = torch.Generator().manual_seed(11)
        for k in (1, 2, 4, 5):
            with self.subTest(k=k):
                output = contractive_random_k(vector, k, generator)
                selected = output != 0
                self.assertEqual(int(selected.sum()), k)
                torch.testing.assert_close(output[selected], vector[selected], rtol=0, atol=0)
                torch.testing.assert_close(output[~selected], torch.zeros_like(output[~selected]))
        torch.testing.assert_close(vector, torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0]))

    def test_random_projection_empirically_matches_alpha_k_over_dimension(self):
        vector = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float64)
        generator = torch.Generator().manual_seed(502)
        errors = []
        counts = torch.zeros(4)
        for _ in range(4000):
            compressed = contractive_random_k(vector, 2, generator)
            errors.append(float((compressed - vector).square().sum()))
            counts += (compressed != 0).float()
        # For unscaled uniform coordinate projection: E||C(v)-v||^2=(1-k/d)||v||^2.
        alpha = 2.0 / vector.numel()
        self.assertAlmostEqual(sum(errors) / len(errors), (1 - alpha) * float(vector.square().sum()), delta=0.5)
        torch.testing.assert_close(counts / len(errors), torch.full((4,), alpha), rtol=0, atol=0.035)

    def test_generator_is_reproducible_and_does_not_consume_global_torch_rng(self):
        vector = torch.arange(1, 9, dtype=torch.float32)
        left = torch.Generator().manual_seed(42)
        right = torch.Generator().manual_seed(42)
        state = torch.random.get_rng_state().clone()
        for _ in range(12):
            torch.testing.assert_close(
                contractive_random_k(vector, 3, left),
                contractive_random_k(vector, 3, right), rtol=0, atol=0,
            )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_spec_uses_realized_integer_k_and_common_contraction_parameter(self):
        topk = compressor_spec(7, 0.4, "topk")
        randomk = compressor_spec(7, 0.4, "random_contractive")
        for specification in (topk, randomk):
            self.assertEqual(specification["k"], 2)
            self.assertAlmostEqual(specification["contraction_alpha"], 2.0 / 7)
            self.assertEqual(specification["value_scaling"], 1.0)


class ComponentIntegrationTests(unittest.TestCase):
    def assert_batches_equal(self, left, right):
        self.assertEqual(len(left), len(right))
        for expected, actual in zip(left, right):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_full_matches_existing_extension_for_two_complete_rounds(self):
        datasets, model = fixtures()
        full = make_algorithm("full", datasets=datasets, model=model)
        existing = ByzEF21MProx_Ext(
            epoch_num=2, client_num=len(datasets), client_dataset_list=datasets,
            test_dataset=datasets[0], model=copy.deepcopy(model), device=torch.device("cpu"),
            config=copy.deepcopy(full.config),
        )
        for round_id in range(2):
            one_round(full, round_id)
            one_round(existing, round_id)
            torch.testing.assert_close(
                params_to_vec(full.server_config["model"]),
                params_to_vec(existing.server_config["model"]), rtol=0, atol=0,
            )
            for actual, expected in zip(full.client_config_list, existing.client_config_list):
                for field in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                    torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
            self.assertEqual(full.record_data["epoch_train_loss"], existing.record_data["epoch_train_loss"])

    def test_polyak_changes_only_estimator_and_preserves_prox_and_ef21(self):
        datasets, model = fixtures()
        full = make_algorithm("full", datasets=datasets, model=model)
        polyak = make_algorithm("polyak", datasets=datasets, model=model)
        for learner in (full, polyak):
            learner.server_dispatch(0)
        torch.testing.assert_close(full.server_config["x_next"], polyak.server_config["x_next"], rtol=0, atol=0)
        polyak.gradients.clear()
        for client_id, client in enumerate(polyak.client_config_list):
            old_v, old_g = client["v_vec"].clone(), client["g_vec"].clone()
            polyak.client_update(client_id, 0)
            expected_v = 0.75 * old_v + 0.25 * polyak.gradients[-1]["gradient"]
            torch.testing.assert_close(client["v_vec"], expected_v)
            delta = expected_v - old_g
            selected = delta.abs().topk(delta.numel() // 2).indices
            expected_c = torch.zeros_like(delta)
            expected_c[selected] = delta[selected]
            torch.testing.assert_close(client["c_vec"], expected_c)
            torch.testing.assert_close(client["g_vec"], old_g + expected_c)
            self.assert_batches_equal(full._next_batch(client_id), polyak.batches[client_id][-1])
        self.assertEqual(len(polyak.gradients), polyak.client_num)

    def test_random_variant_matches_full_when_all_coordinates_are_retained(self):
        datasets, model = fixtures()
        full = make_algorithm("full", {"compress_ratio": 1.0}, datasets, model)
        randomized = make_algorithm("random_contractive", {"compress_ratio": 1.0}, datasets, model)
        for round_id in range(2):
            one_round(full, round_id)
            one_round(randomized, round_id)
            torch.testing.assert_close(
                params_to_vec(randomized.server_config["model"]),
                params_to_vec(full.server_config["model"]), rtol=0, atol=0,
            )
            for actual, expected in zip(randomized.client_config_list, full.client_config_list):
                for field in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                    torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
            self.assertEqual(randomized.record_data["epoch_train_loss"], full.record_data["epoch_train_loss"])

    def test_subgradient_and_prox_handle_the_same_l1_on_weights_and_biases(self):
        parameter = torch.tensor([0.0, 0.02, -0.08, 0.5, 0.03, -0.02])
        gradient = torch.tensor([0.3, 0.3, -0.3, 0.1, 0.5, -0.5])
        models = {}
        for variant in ("full", "subgradient"):
            learner = make_algorithm(variant)
            vec_to_params(learner.server_config["model"], parameter)
            for client in learner.client_config_list:
                client["server_g_vec"] = gradient.clone()
            learner.server_dispatch(0)
            models[variant] = learner.server_config["x_next"]
        preprox = parameter - 0.2 * gradient
        expected_prox = preprox.sign() * (preprox.abs() - 0.06).clamp_min(0)
        expected_subgradient = parameter - 0.2 * (gradient + 0.3 * parameter.sign())
        torch.testing.assert_close(models["full"], expected_prox)
        torch.testing.assert_close(models["subgradient"], expected_subgradient)
        # The last two coordinates are nn.Linear biases; both branches regularize them.
        torch.testing.assert_close(models["full"][-2:], expected_prox[-2:])
        torch.testing.assert_close(models["subgradient"][-2:], expected_subgradient[-2:])
        self.assertFalse(torch.allclose(models["full"], models["subgradient"]))

    def test_random_compression_stream_cannot_shift_paired_minibatches_or_global_rng(self):
        datasets, model = fixtures()
        learners = [make_algorithm(variant, datasets=datasets, model=model) for variant in VARIANTS]
        for learner in learners:
            learner.server_dispatch(0)
            learner.gradients.clear()
            before = torch.random.get_rng_state().clone()
            for client_id in range(learner.client_num):
                learner.client_update(client_id, 0)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        # Initialization and the actual client update already consumed two batches.
        # Six additional batches cross a loader restart and finish two local epochs.
        for step in range(6):
            for learner in learners:
                torch.rand(11 + step)
                for client_id in range(learner.client_num):
                    learner._next_batch(client_id)
        reference = learners[0]
        for client_id in range(reference.client_num):
            self.assertEqual(len(reference.batches[client_id]), 8)
            for learner in learners[1:]:
                for expected, actual in zip(reference.batches[client_id], learner.batches[client_id]):
                    self.assert_batches_equal(expected, actual)

    def test_rejects_conflicting_components_and_different_regularizer(self):
        for variant, updates in (
            ("full", {"momentum_type": "heavy_ball"}),
            ("polyak", {"momentum_type": "storm"}),
            ("full", {"compress_method": "randk"}),
            ("full", {"prox_type": "none"}),
            ("subgradient", {"prox_lam": 0.0}),
        ):
            with self.subTest(variant=variant, updates=updates):
                with self.assertRaises(ValueError):
                    make_algorithm(variant, updates)


class CompositeObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.features = torch.tensor([
            [0.0, 0.0], [1.0, -0.5], [-0.5, 0.8], [1.5, 1.0], [0.3, -1.0],
        ], dtype=torch.float64)
        self.labels = torch.tensor([0, 1, 1, 0, 1])
        # Exclude Byzantine client 0. Honest datasets have different sizes and
        # overlap at sample 1, so averaging their union would be incorrect.
        self.indices = [[4], [0, 1, 2], [1, 3]]
        with torch.random.fork_rng(devices=[]):
            self.model = nn.Linear(2, 2).double()
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[0.5, -0.2], [-0.4, 0.3]], dtype=torch.float64))
            self.model.bias.copy_(torch.tensor([0.25, -0.15], dtype=torch.float64))
        self.objective = honest_objective_data(
            self.features, self.labels, self.indices, 1, torch, torch.device("cpu"),
        )

    def test_honest_objective_keeps_overlap_multiplicity_and_equal_client_weights(self):
        features, labels, weights = self.objective
        torch.testing.assert_close(features, self.features[:4])
        torch.testing.assert_close(labels, self.labels[:4])
        torch.testing.assert_close(weights, torch.tensor([1 / 6, 5 / 12, 1 / 6, 1 / 4], dtype=torch.float64))
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        losses = torch.nn.functional.cross_entropy(
            self.model(self.features), self.labels, reduction="none",
        )
        manual_ce = 0.5 * (losses[[0, 1, 2]].mean() + losses[[1, 3]].mean())
        actual = evaluate_metrics(
            self.model, self.objective, (self.features, self.labels), 0.3, 2, torch,
        )
        self.assertAlmostEqual(actual["train_ce"], float(manual_ce), places=12)
        self.assertNotAlmostEqual(actual["train_ce"], float(losses[:4].mean()), places=6)

    def test_reported_composite_objective_includes_bias_with_the_same_l1_coefficient(self):
        actual = evaluate_metrics(
            self.model, self.objective, (self.features, self.labels), 0.3, 3, torch,
        )
        # |W|_1=1.4, |b|_1=0.4: bias must contribute to both logged L1 values.
        self.assertAlmostEqual(actual["l1_norm"], 1.8, places=12)
        self.assertAlmostEqual(actual["l1_penalty"], 0.54, places=12)
        self.assertAlmostEqual(actual["train_objective"], actual["train_ce"] + 0.54, places=12)
        logits = self.model(self.features)
        manual_test_ce = torch.nn.functional.cross_entropy(logits, self.labels).item()
        manual_accuracy = float((logits.argmax(1) == self.labels).double().mean())
        self.assertAlmostEqual(actual["test_ce"], manual_test_ce, places=12)
        self.assertAlmostEqual(actual["test_accuracy"], manual_accuracy, places=12)

    def test_evaluation_chunking_preserves_values_model_mode_and_torch_rng(self):
        reference = None
        for training in (True, False):
            for batch_size in (1, 2, 7):
                with self.subTest(training=training, batch_size=batch_size):
                    self.model.train(training)
                    state = torch.random.get_rng_state().clone()
                    values = evaluate_metrics(
                        self.model, self.objective, (self.features, self.labels),
                        0.3, batch_size, torch,
                    )
                    self.assertEqual(self.model.training, training)
                    self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                    if reference is None:
                        reference = values
                    for metric in reference:
                        self.assertAlmostEqual(values[metric], reference[metric], places=12)


if __name__ == "__main__":
    unittest.main()

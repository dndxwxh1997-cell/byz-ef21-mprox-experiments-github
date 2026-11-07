"""CPU bitwise checks that history relocation changes no algorithm state."""

import copy
import random
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from framework.federated.ByzEF21MProx import params_to_vec, vec_to_params
from framework.federated.grid_runtime import CPUHistory, cpu_history_learner_class
from train_cnn_component_ablation import learner_class


VARIANTS = ("full", "polyak", "subgradient", "no_ef21")
AGGREGATORS = ("rfa", "cwtm")
ATTACKS = ("sign_flip", "ipm", "label_flip", "alie")


def random_state():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()


def restore_random_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.random.set_rng_state(state[2])


def new_inputs(variant, aggregator, attack):
    features = torch.arange(24, dtype=torch.float32).reshape(12, 2) / 7 - 1
    labels = torch.arange(12) % 2
    # Two batches per client force iterator rollover within the three rounds.
    datasets = [TensorDataset(features[i:i + 4].clone(), labels[i:i + 4].clone())
                for i in range(4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(194)
        model = nn.Linear(2, 2)
    return dict(
        epoch_num=3, client_num=4, client_dataset_list=datasets,
        test_dataset=datasets[0], model=model, device=torch.device("cpu"),
        config=dict(
            variant=variant, gamma=0.01, beta=0.1, batch_size=2,
            data_seed=42, compression_seed=1000168,
            prox_type="l1", prox_lam=1e-4, compress_ratio=0.1,
            robust_agg=aggregator, assumed_byz=1,
            attack_num=1, byzantine_attack=True, attack_type=attack,
        ),
    )


def one_round(learner, round_index):
    learner.start_round_diagnostics(round_index + 1)
    learner.server_dispatch(round_index)
    for index in range(learner.client_num):
        learner.client_update(index, round_index)
    for index in range(learner.client_num):
        learner.client_upload(index, round_index)
    learner.server_aggregate(round_index)


class CNNGridRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assert_rng_equal(self, left, right):
        self.assertEqual(left[0], right[0])
        self.assertEqual(left[1][0], right[1][0])
        self.assertTrue(np.array_equal(left[1][1], right[1][1]))
        self.assertEqual(left[1][2:], right[1][2:])
        self.assertTrue(torch.equal(left[2], right[2]))

    def assert_tensor_identical(self, left, right):
        self.assertEqual(left.dtype, right.dtype)
        self.assertEqual(left.shape, right.shape)
        self.assertTrue(torch.equal(left.detach().cpu(), right.detach().cpu()))

    def assert_state_equal(self, actual, reference):
        self.assertIsInstance(actual.server_config["x_history"], CPUHistory)
        self.assertEqual(type(actual), type(reference))
        self.assertEqual(actual.config, reference.config)
        self.assert_tensor_identical(params_to_vec(actual.server_config["model"]),
                                     params_to_vec(reference.server_config["model"]))
        for name in ("x_t", "x_next"):
            self.assertEqual(name in actual.server_config, name in reference.server_config)
            if name in actual.server_config:
                self.assert_tensor_identical(actual.server_config[name], reference.server_config[name])
        for left, right in zip(actual.client_config_list, reference.client_config_list):
            for name in ("v_vec", "g_vec", "c_vec", "server_g_vec"):
                self.assertEqual(name in left, name in right)
                if name in left:
                    self.assert_tensor_identical(left[name], right[name])
            self.assert_tensor_identical(params_to_vec(left["model"]), params_to_vec(right["model"]))
            self.assert_tensor_identical(left["loader"].generator.get_state(),
                                         right["loader"].generator.get_state())
            self.assertEqual(left["queue"].qsize(), right["queue"].qsize())
            self.assertEqual(left["loader_iter"]._num_yielded, right["loader_iter"]._num_yielded)
            for left_data, right_data in zip(left["dataset"].tensors, right["dataset"].tensors):
                self.assert_tensor_identical(left_data, right_data)
        self.assertEqual(actual.record_data, reference.record_data)
        self.assertEqual(actual.round_compression_diagnostics(), reference.round_compression_diagnostics())
        left_history = actual.server_config["x_history"]
        right_history = reference.server_config["x_history"]
        self.assertEqual(len(left_history), len(right_history))
        for left, right in zip(left_history, right_history):
            self.assertEqual(left.device.type, "cpu")
            self.assertFalse(left.requires_grad)
            self.assert_tensor_identical(left, right)
            self.assertNotEqual(left.data_ptr(), right.data_ptr())

    def test_history_snapshots_are_detached_independent_cpu_copies(self):
        source = torch.tensor([2.0, -1.0], requires_grad=True)
        history = CPUHistory([source])
        history.append(source * 3)
        with torch.no_grad():
            source.add_(5)
        self.assert_tensor_identical(history[0], torch.tensor([2.0, -1.0]))
        self.assert_tensor_identical(history[1], torch.tensor([6.0, -3.0]))
        self.assertTrue(all(value.device.type == "cpu" for value in history))
        self.assertTrue(all(not value.requires_grad for value in history))

    def test_all_32_algorithm_attack_aggregation_combinations_are_bitwise_equal(self):
        saved_rng = random_state()
        try:
            for variant in VARIANTS:
                for aggregator in AGGREGATORS:
                    for attack in ATTACKS:
                        with self.subTest(variant=variant, aggregator=aggregator, attack=attack):
                            random.seed(133)
                            np.random.seed(133)
                            torch.manual_seed(133)
                            arguments = new_inputs(variant, aggregator, attack)
                            before = random_state()
                            reference = learner_class(variant)(**copy.deepcopy(arguments))
                            reference_rng = random_state()
                            restore_random_state(before)
                            actual = cpu_history_learner_class(variant)(**copy.deepcopy(arguments))
                            self.assert_rng_equal(random_state(), reference_rng)
                            self.assert_state_equal(actual, reference)
                            for round_index in range(3):
                                before = random_state()
                                one_round(reference, round_index)
                                reference_rng = random_state()
                                restore_random_state(before)
                                one_round(actual, round_index)
                                self.assert_rng_equal(random_state(), reference_rng)
                                self.assert_state_equal(actual, reference)
                            # Confirm the future batch, including any rollover, is paired.
                            for index in range(4):
                                for left, right in zip(actual._next_batch(index), reference._next_batch(index)):
                                    self.assert_tensor_identical(left, right)
                            before = random_state()
                            reference_index = np.random.randint(0, len(reference.server_config["x_history"]))
                            reference_rng = random_state()
                            restore_random_state(before)
                            actual_index = np.random.randint(0, len(actual.server_config["x_history"]))
                            self.assertEqual(actual_index, reference_index)
                            self.assert_rng_equal(random_state(), reference_rng)
                            vec_to_params(reference.server_config["model"], reference.server_config["x_history"][reference_index])
                            vec_to_params(actual.server_config["model"], actual.server_config["x_history"][actual_index])
                            self.assert_tensor_identical(params_to_vec(actual.server_config["model"]),
                                                         params_to_vec(reference.server_config["model"]))
        finally:
            restore_random_state(saved_rng)


if __name__ == "__main__":
    unittest.main()

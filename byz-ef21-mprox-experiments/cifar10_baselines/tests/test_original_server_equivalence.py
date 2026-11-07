"""Compare state transitions against original Ext bodies on fixed tensors.

No dataset, network, model forward, gradient calculation or training is used.
"""

import ast
import copy
import math
from pathlib import Path
import queue
import sys
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_core import BaselineEngine, METHODS, _load_original, _SOURCE_NAMES
from core import approximate_inverse_normal


class ParameterBox:
    """Minimal tensor container, deliberately providing no forward method."""
    def __init__(self, values):
        self.tensor = values.detach().clone()

    def parameters(self):
        return iter([self.tensor])

    def to(self, device):
        self.tensor = self.tensor.to(device)
        return self


def original_namespace():
    path = ROOT / "original_sources" / "train_comparison.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"params_to_vec", "vec_to_params", "geometric_median_torch",
             "coordinate_wise_trimmed_mean_torch", "apply_byzantine_attack",
             "_approx_inv_norm"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(torch=torch, nn=torch.nn, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.endswith("_Ext"):
            method = next(item for item in node.body
                          if isinstance(item, ast.FunctionDef) and item.name == "server_aggregate")
            local = dict(namespace)
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), local)
            namespace[node.name] = local["server_aggregate"]
    return namespace


CLASS_NAMES = ("BR_CSGD_Ext", "BR_DIANA_Ext", "ByzVR_MARINA_Ext",
               "ByzEF21_SGDM_Ext", "ByzEF21MProx_Ext")
ATTACK_NAMES = dict(SF="sign_flip", IPM="ipm", LF="label_flip", ALIE="alie")


class OriginalServerEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = original_namespace()

    def fixture(self, method, aggregator, attack):
        engine = BaselineEngine.__new__(BaselineEngine)
        engine.method, engine.aggregator, engine.attack = method, aggregator, attack
        engine.gamma, engine.diana_alpha = (0.005 if method in METHODS[:3] else 0.01), 0.01
        engine.n_clients, engine.n_byzantine = 20, 9
        engine.alie_z = approximate_inverse_normal(10 / 11)
        current = torch.tensor([0.0, 2.0, -3.0, 1e-7], dtype=torch.float32)
        engine.model = ParameterBox(current)
        clients = [dict(server_h_vec=torch.tensor([0.2, -0.4, 0.6, 0.8]) * (i + 1),
                        server_g_vec=torch.tensor([-0.1, 0.3, -0.5, 0.9]) * (i + 1))
                   for i in range(20)]
        state = dict(model=engine.model, queue=queue.Queue(), x_t=current,
                     x_next=torch.tensor([0.5, -0.25, 2.0, -1.0]),
                     server_h_global=torch.tensor([0.15, 0.2, 0.6, 0.9]))
        engine._legacy = types.SimpleNamespace(server_config=state, client_config_list=clients)
        reference = types.SimpleNamespace(
            server_config={key: copy.deepcopy(value) for key, value in state.items() if key != "queue"},
            client_config_list=copy.deepcopy(clients), client_num=20, device=torch.device("cpu"),
            config=dict(gamma=engine.gamma, alpha=0.01))
        reference.server_config["queue"] = queue.Queue()
        if aggregator == "RFA":
            reference._aggregate_F = self.original["geometric_median_torch"]
        else:
            reference._aggregate_F = lambda vectors: self.original["coordinate_wise_trimmed_mean_torch"](vectors, 9)
        reference._apply_attack = lambda packages, key: self.original["apply_byzantine_attack"](
            packages, key, ATTACK_NAMES[attack], 9)
        return engine, reference

    def test_all_forty_server_transitions_match_original_main(self):
        self.cases_checked = 0
        messages = [torch.tensor([(i + 1) * 0.13, (-1) ** i * 0.31,
                                  i * i * 0.017 - 1.0, (i % 3) * 0.7 - 0.4], dtype=torch.float32)
                    for i in range(20)]
        for method, class_name in zip(METHODS, CLASS_NAMES):
            for aggregator in ("RFA", "CWTM"):
                for attack in ATTACK_NAMES:
                    with self.subTest(method=method, aggregator=aggregator, attack=attack):
                        engine, reference = self.fixture(method, aggregator, attack)
                        key = ("delta_vec" if method == "BR-DIANA" else
                               "g_new_vec" if method == "Byz-VR-MARINA" else "c_vec")
                        for i, message in enumerate(messages):
                            reference.server_config["queue"].put(dict(index=i, **{key: message.clone()}))
                        received = engine._attack_messages([message.clone() for message in messages])
                        self.original[class_name](reference, 0)
                        engine._server_aggregate_ext(received)
                        torch.testing.assert_close(engine.model.tensor,
                                                   reference.server_config["model"].tensor, rtol=0, atol=0)
                        for name in ("server_h_global",):
                            torch.testing.assert_close(engine._legacy.server_config[name],
                                                       reference.server_config[name], rtol=0, atol=0)
                        for actual, expected in zip(engine._legacy.client_config_list,
                                                    reference.client_config_list):
                            for name in ("server_h_vec", "server_g_vec"):
                                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
                        self.cases_checked += 1
        self.assertEqual(self.cases_checked, 40)

    def test_post_attack_vectors_match_original_without_mutating_clients(self):
        messages = [torch.tensor([float(i), 1.0 - i, 0.0, i % 2], dtype=torch.float32)
                    for i in range(20)]
        preserved = [message.clone() for message in messages]
        for attack in ATTACK_NAMES:
            engine, _ = self.fixture("Byz-EF21-MPROX", "RFA", attack)
            packages = [dict(c_vec=message.clone()) for message in messages]
            self.original["apply_byzantine_attack"](packages, "c_vec", ATTACK_NAMES[attack], 9)
            actual = engine._attack_messages(messages)
            for result, expected in zip(actual, packages):
                torch.testing.assert_close(result, expected["c_vec"], rtol=0, atol=0)
            for result, expected in zip(messages, preserved):
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_direct_original_dispatch_uses_declared_l1_updates(self):
        current = torch.tensor([0.0, 2.0, -3.0, 1e-7], dtype=torch.float32)
        estimates = [torch.tensor([0.25, -0.5, 0.125, 0.2]) * (i + 1) for i in range(20)]
        aggregate = torch.stack(estimates).mean(dim=0)
        for method in METHODS:
            with self.subTest(method=method):
                module = _load_original(method)
                algorithm = getattr(module, _SOURCE_NAMES[method])
                legacy = algorithm.__new__(algorithm)
                legacy.client_num = 20
                legacy.config = dict(gamma=0.01, prox_lam=0.2, prox_type="l1")
                legacy.server_config = dict(model=ParameterBox(current), x_history=[current.clone()])
                legacy.client_config_list = [dict(server_g_vec=estimate.clone(), queue=queue.Queue())
                                             for estimate in estimates]
                legacy._aggregate_F = lambda vectors: torch.stack(vectors).mean(dim=0)
                algorithm.server_dispatch(legacy, 0)
                if method in METHODS[:2]:
                    self.assertNotIn("x_next", legacy.server_config)
                    torch.testing.assert_close(legacy.server_config["x_t"], current, rtol=0, atol=0)
                else:
                    if method == METHODS[-1]:
                        candidate = current - 0.01 * aggregate
                        expected = torch.sign(candidate) * torch.clamp(candidate.abs() - 0.002, min=0)
                    else:
                        expected = current - 0.01 * (aggregate + 0.2 * torch.sign(current))
                    torch.testing.assert_close(legacy.server_config["x_next"], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

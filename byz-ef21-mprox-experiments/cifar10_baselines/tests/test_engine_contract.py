"""Synthetic adapter checks; no network model forward or training is executed.

Run from the package root: python -B tests/test_engine_contract.py
Only prescribed gradient vectors are used.  NeverForward raises if the adapter
accidentally tries to execute any model forward.
"""
import json
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import baseline_core as b
from communication import CommunicationLedger


class NeverForward(nn.Linear):
    def forward(self, *args, **kwargs):
        raise AssertionError("Real model forward forbidden in synthetic check")


def fake_gradient(legacy, model, batch):
    model._baseline_last_full_gradient = False
    return torch.arange(1., 11.) / 10 + 0.2 * b.parameters_to_vector(model), 1.0


def fake_full(model, dataset, device, batch_size=64):
    model._baseline_last_full_gradient = True
    return torch.arange(1., 11.) / 10 + 0.2 * b.parameters_to_vector(model), 1.0


def main():
    module = b._load_original("Byz-VR-MARINA")
    saved = module._full_grad
    module._full_grad = fake_full
    checks = 0
    try:
        for method in b.METHOD_IDS:
            for agg in ("RFA", "CWTM"):
                for attack in ("SF", "IPM", "LF", "ALIE"):
                    torch.manual_seed(42)
                    model = NeverForward(10, 1, bias=False)
                    with torch.no_grad():
                        model.weight.copy_(torch.linspace(-.5, .5, 10).reshape(1, 10))
                    ds = TensorDataset(torch.zeros(6, 10), torch.zeros(6, dtype=torch.long))
                    loaders = [DataLoader(ds, batch_size=2) for _ in range(5)]
                    engine = b.BaselineEngine(
                        model, loaders, method, agg, attack, n_byzantine=2, gamma=.05,
                        l1_lambda=.2, compress_ratio=.2, prob_full=1.)
                    legacy = engine._legacy
                    legacy._stoch_grad = types.MethodType(fake_gradient, legacy)
                    initial = engine.initialize()
                    assert len(initial) == (0 if method in b.METHOD_IDS[:2] else 5)
                    ledger = CommunicationLedger(5, 10)
                    ledger.record_initialization(initial)
                    assert ledger.snapshot()["communication_B_T_bits"] == 0
                    checks += 2
                    for t in range(1, 4):
                        old = engine.parameters_vector()
                        clients = legacy.client_config_list
                        oldg = [c.get("server_g_vec", torch.zeros(10)).clone() for c in clients]
                        oldh = legacy.server_config.get("server_h_global", torch.zeros(10)).clone()
                        result = engine.step(t)
                        key = ("delta_vec" if method == "br_diana" else
                               "g_new_vec" if method == "byz_vr_marina" else "c_vec")
                        raw = [c[key] for c in clients]
                        received = engine._attack_messages(raw)
                        if method == "br_csgd":
                            expected = old - engine.gamma * engine._aggregate(received)
                        elif method == "br_diana":
                            aggregate = engine._aggregate(received)
                            expected = old - engine.gamma * (oldh + aggregate)
                            assert torch.equal(legacy.server_config["server_h_global"],
                                               oldh + engine.diana_alpha * aggregate)
                            checks += 1
                        else:
                            aggregate = engine._aggregate(oldg)
                            if method == "byz_ef21_mprox":
                                candidate = old - engine.gamma * aggregate
                                expected = candidate.sign() * torch.clamp(
                                    candidate.abs() - engine.gamma * engine.l1_lambda, min=0)
                                assert len(legacy.server_config["x_history"]) == 1
                            else:
                                expected = old - engine.gamma * (
                                    aggregate + engine.l1_lambda * old.sign())
                            for i, client in enumerate(clients):
                                target = (received[i] if method == "byz_vr_marina"
                                          else oldg[i] + received[i])
                                assert torch.equal(client["server_g_vec"], target)
                                assert client["server_g_vec"].data_ptr() != client["g_vec"].data_ptr()
                                checks += 2
                        assert torch.equal(engine.parameters_vector(), expected)
                        assert all(row["nnz"] == torch.count_nonzero(received[i]).item()
                                   for i, row in enumerate(result["messages"]))
                        counted = ledger.record_round(t, result["messages"])
                        assert (counted["communication_B_T_bits"]
                                == counted["communication_cumulative_total_bits"] / 5)
                        if method == "byz_vr_marina":
                            assert result["marina_full_refresh_clients"] == 5
                            assert all(row["nnz"] == 10 for row in result["messages"])
                        checks += 4
        for probability in (0., 1.):
            model = NeverForward(10, 1, bias=False)
            engine = b.BaselineEngine(
                model, [DataLoader(ds, batch_size=2) for _ in range(5)],
                "byz_vr_marina", "CWTM", "SF", n_byzantine=2,
                prob_full=probability, compress_ratio=.2)
            engine._legacy._stoch_grad = types.MethodType(fake_gradient, engine._legacy)
            engine.initialize()
            assert engine.step(1)["marina_full_refresh_clients"] == int(probability) * 5
            checks += 1
        for name in b.METHODS[:3]:
            vector = torch.arange(1., 11.)
            compressed = b._load_original(name).compress(vector, method="randk", ratio=.2)
            assert compressed.ne(0).sum() == 2
            assert torch.equal(compressed[compressed.ne(0)], vector[compressed.ne(0)] * 5)
            checks += 2
    finally:
        module._full_grad = saved
    print(json.dumps(dict(status="passed", synthetic_checks=checks, real_model_forwards=0,
                          training_runs=0, scenario_count=40, formal_results_generated=False)))


if __name__ == "__main__":
    main()

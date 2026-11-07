"""Protocol checks: shared validation selection, disjoint split and final xT."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

import train_component_pilot as pilot


class ValidationOnlyRecord(dict):
    """Any attempt to select using official test metrics fails the test."""

    def __getitem__(self, key):
        if str(key).startswith("test"):
            raise AssertionError("Pilot selection read an official test metric")
        return super().__getitem__(key)

    def get(self, key, *args):
        if str(key).startswith("test"):
            raise AssertionError("Pilot selection read an official test metric")
        return super().get(key, *args)


def synthetic_runs(candidates, defaults=20.0):
    return {
        candidate["id"]: {
            variant: {
                "status": "complete",
                "metrics": [ValidationOnlyRecord(validation_ce=defaults, test_accuracy=1.0)
                            for _ in range(60)],
            }
            for variant in pilot.VARIANT_LABELS
        }
        for candidate in candidates
    }


def set_tail(group, scores, prefix=1000.0):
    for variant, score in zip(pilot.VARIANT_LABELS, scores):
        group[variant]["metrics"] = (
            [ValidationOnlyRecord(validation_ce=prefix, test_accuracy=0.0) for _ in range(10)]
            + [ValidationOnlyRecord(validation_ce=score, test_accuracy=1.0) for _ in range(50)]
        )


class PilotSelectionTests(unittest.TestCase):
    def test_ten_shared_budget_candidates_and_only_six_selectable_settings(self):
        candidates = pilot.candidate_settings()
        self.assertEqual(len(candidates), 10)
        self.assertEqual(len({item["id"] for item in candidates}), 10)
        selectable = [item for item in candidates if item["purpose"] == "shared_gamma_beta_selection"]
        self.assertEqual(len(selectable), 6)
        self.assertEqual({(item["gamma"], item["beta"]) for item in selectable},
                         {(gamma, beta) for gamma in (0.005, 0.01, 0.03) for beta in (0.03, 0.1)})
        self.assertTrue(all(item["prox_lam"] == 0.001 and item["compress_ratio"] == 0.1
                            for item in selectable))
        self.assertEqual(sum(item["purpose"] == "lambda_sensitivity_only" for item in candidates), 2)
        self.assertEqual(sum(item["purpose"] == "compression_sensitivity_only" for item in candidates), 2)

    def test_selection_uses_equal_variant_tail_validation_not_test_or_full_method_gap(self):
        candidates = pilot.candidate_settings()
        runs = synthetic_runs(candidates)
        # Candidate 0 gives full a large advantage but has worse across-method CE.
        set_tail(runs[candidates[0]["id"]], (0.0, 4.0, 4.0, 4.0), prefix=-1000.0)
        set_tail(runs[candidates[1]["id"]], (3.0, 2.0, 2.0, 2.0), prefix=1000.0)
        set_tail(runs[candidates[2]["id"]], (2.5, 2.5, 2.5, 2.5))
        # Sensitivity settings are excluded even when their validation score wins.
        for candidate in candidates[6:]:
            set_tail(runs[candidate["id"]], (0.0, 0.0, 0.0, 0.0))
        result = pilot.select_shared(candidates, runs, 50)
        self.assertEqual(result["selected_setting"]["id"], candidates[1]["id"])
        row = next(item for item in result["candidates"] if item["id"] == candidates[1]["id"])
        self.assertAlmostEqual(row["mean_validation_tail_ce"], 2.25)
        self.assertEqual(len(row["validation_tail_ce_by_variant"]), 4)
        self.assertTrue(all(not item["eligible_for_selection"] for item in result["candidates"][6:]))

    def test_failed_variant_excludes_the_whole_candidate_and_ties_use_list_order(self):
        candidates = pilot.candidate_settings()
        runs = synthetic_runs(candidates)
        set_tail(runs[candidates[0]["id"]], (0.0, 0.0, 0.0, 0.0))
        runs[candidates[0]["id"]]["random_contractive"]["status"] = "failed"
        set_tail(runs[candidates[1]["id"]], (1.0, 1.0, 1.0, 1.0))
        set_tail(runs[candidates[2]["id"]], (1.0, 1.0, 1.0, 1.0))
        result = pilot.select_shared(candidates, runs, 50)
        self.assertEqual(result["selected_setting"]["id"], candidates[1]["id"])
        row = result["candidates"][0]
        self.assertFalse(row["all_variants_complete"])

    def test_no_complete_selectable_candidate_raises_even_if_sensitivity_is_complete(self):
        candidates = pilot.candidate_settings()
        runs = synthetic_runs(candidates)
        for candidate in candidates[:6]:
            runs[candidate["id"]]["full"]["status"] = "failed"
        with self.assertRaises(RuntimeError):
            pilot.select_shared(candidates, runs, 50)

    def test_nonfinite_or_empty_completed_history_excludes_whole_candidate(self):
        candidates = pilot.candidate_settings()
        runs = synthetic_runs(candidates)
        set_tail(runs[candidates[0]["id"]], (0.0, 0.0, 0.0, 0.0))
        runs[candidates[0]["id"]]["full"]["metrics"][-1]["validation_ce"] = float("nan")
        set_tail(runs[candidates[1]["id"]], (0.0, 0.0, 0.0, 0.0))
        runs[candidates[1]["id"]]["polyak"]["metrics"] = []
        set_tail(runs[candidates[2]["id"]], (1.0, 1.0, 1.0, 1.0))
        result = pilot.select_shared(candidates, runs, 50)
        self.assertEqual(result["selected_setting"]["id"], candidates[2]["id"])
        self.assertTrue(all(not row["eligible_for_selection"] for row in result["candidates"][:2]))


class PilotSplitAndOutputTests(unittest.TestCase):
    def test_validation_is_disjoint_from_every_pilot_client_and_split_replays(self):
        args = pilot.parse_args(["--smoke", "--device", "cpu"])
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent)) as temporary:
            out = Path(temporary)
            original = pilot.prepare_partitions(args, out, 256, np)
            replay = pilot.prepare_partitions(args, out, 256, np)
            self.assertEqual(original, replay)
            final, train, validation, _, _ = original
            self.assertEqual(len(validation), 32)
            self.assertEqual(len(set(validation)), 32)
            for full, reduced in zip(final, train):
                self.assertEqual(len(full), 64)
                self.assertFalse(set(reduced).intersection(validation))
                self.assertEqual(reduced, [index for index in full if index not in set(validation)])
            payload = json.loads((out / "pilot_data_split.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["pilot_validation_disjoint"])
            self.assertTrue(payload["final_refits_validation"])

    def test_original_result_directories_are_rejected_before_any_run(self):
        for out in (pilot.OLD_RESULTS, pilot.OLD_RESULTS / "mnist_linear_cwtm_ipm" / "new"):
            with self.subTest(out=out), mock.patch.object(pilot, "run") as run:
                with self.assertRaises(ValueError):
                    pilot.main(["--smoke", "--device", "cpu", "--out", str(out)])
                run.assert_not_called()

    def test_one_small_pilot_logs_validation_and_saves_xT_before_random_output(self):
        args = pilot.parse_args(["--smoke", "--device", "cpu"])
        args.eval_batch_size = 16
        features = torch.arange(128, dtype=torch.float32).reshape(64, 2) / 100.0
        labels = torch.arange(64) % 2
        indices = [list(range(16 * i, 16 * (i + 1))) for i in range(4)]
        device = torch.device("cpu")
        datasets, local, objective = pilot.make_data(indices, features, labels, 1, torch, device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = nn.Linear(2, 2)
        initial = copy.deepcopy(model.state_dict())
        setting = dict(pilot.candidate_settings()[0], variant="full")
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent)) as temporary:
            out = Path(temporary)
            # This forces the separate random-output checkpoint to x0, making
            # accidental saving of that model as xT observable.
            with mock.patch.object(np.random, "randint", return_value=0):
                result = pilot.run_one(
                    args, "pilot", setting, 2026, model, datasets, local,
                    objective, (features[:8], labels[:8]), 2, device, out, 1, np, torch,
                )
            self.assertEqual(result["status"], "complete", result.get("error"))
            with (out / result["csv_log"]).open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([int(row["round"]) for row in rows], [0, 1, 2])
            self.assertTrue(all("validation_ce" in row and "validation_accuracy" in row for row in rows))
            self.assertTrue(all(not any(key.startswith("test_") for key in row) for row in rows))
            self.assertTrue(all("exact_zero_fraction" in row and "compression_relative_error" in row for row in rows))
            with (out / result["compression_client_log"]).open(newline="", encoding="utf-8") as source:
                compressed = list(csv.DictReader(source))
            self.assertEqual(len(compressed), 6)
            self.assertEqual({int(row["round"]) for row in compressed}, {1, 2})
            final = torch.load(str(out / result["final_checkpoint"]), map_location="cpu")
            sampled = torch.load(str(out / result["sampled_output_checkpoint"]), map_location="cpu")
            self.assertEqual(final["round"], 2)
            self.assertEqual(final["final_metrics"], result["metrics"][-1])
            self.assertEqual(final["parameter_sha256"], result["final_parameter_sha256"])
            self.assertEqual(sampled["sampled_output_round"], 0)
            self.assertTrue(any(not torch.equal(final["model_state_dict"][key], initial[key]) for key in initial))
            for key in initial:
                torch.testing.assert_close(sampled["model_state_dict"][key], initial[key], rtol=0, atol=0)
                torch.testing.assert_close(model.state_dict()[key], initial[key], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

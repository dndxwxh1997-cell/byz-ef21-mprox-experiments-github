"""Pure-stdlib runner contract checks; never import Torch or execute training."""

import argparse
import ast
from contextlib import redirect_stderr
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_experiments.py"


def runner_namespace():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    wanted_constants = {
        "HERE", "METHODS", "METHOD_DEFAULT_GAMMA", "REGULARIZATION_UPDATES",
        "AGGREGATORS", "ATTACKS", "METHOD_LABELS",
    }
    wanted_functions = {
        "parse_args", "protocol", "validate_output_directory", "read_json",
        "file_hash", "source_hashes",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in wanted_constants
                for target in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
            nodes.append(node)
    namespace = dict(__file__=str(RUNNER), __doc__="Isolated contract checks",
                     argparse=argparse, Path=Path, math=math, json=json,
                     hashlib=hashlib, BN_POLICY={"test_placeholder": True})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace


class RunnerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = runner_namespace()

    def args(self, *values):
        return self.ns["parse_args"](list(values))

    def rejected(self, *values):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            self.args(*values)
        self.assertEqual(raised.exception.code, 2)

    def common(self, args=None):
        return self.ns["protocol"](args or self.args(), 50000, 10000,
                                    {"sample.py": "abc"}, {"data": "def"})

    def test_default_paired_seed_and_grid_dimensions(self):
        args = self.args()
        self.assertEqual(args.seeds, [42, 43, 44])
        self.assertEqual(len(args.seeds) * len(args.methods)
                         * len(args.aggregators) * len(args.attacks), 120)
        self.assertEqual((args.n_clients, args.n_byzantine), (20, 9))

    def test_custom_three_paired_seeds(self):
        self.assertEqual(self.args("--seeds", "7", "13", "29").seeds, [7, 13, 29])

    def test_wrong_seed_count_is_rejected(self):
        self.rejected("--seeds", "42", "43", "44", "45", "46")
        self.rejected("--seeds", "42", "43")

    def test_duplicate_and_negative_seeds_are_rejected(self):
        self.rejected("--seeds", "42", "43", "43")
        self.rejected("--seeds", "-1", "43", "44")

    def test_original_learning_rates_and_compressors(self):
        settings = self.common()["method_settings"]
        for method in self.ns["METHODS"][:3]:
            self.assertEqual(settings[method]["gamma"], 0.005)
            self.assertEqual(settings[method]["compressor"], "randk")
        for method in self.ns["METHODS"][3:]:
            self.assertEqual(settings[method]["gamma"], 0.01)
            self.assertEqual(settings[method]["compressor"], "topk")

    def test_explicit_common_learning_rate_override(self):
        settings = self.common(self.args("--gamma", "0.003"))["method_settings"]
        self.assertEqual({entry["gamma"] for entry in settings.values()}, {0.003})

    def test_protocol_preserves_full_data_bn_and_method_caveats(self):
        common = self.common()
        self.assertEqual((common["train_size"], common["test_size"]), (50000, 10000))
        self.assertEqual(common["marina_full_gradient_batch_size"], 64)
        self.assertEqual(common["marina_prob_full"], 0.1)
        self.assertEqual(common["diana_alpha"], 0.01)
        self.assertEqual(common["l1_lambda"], 1e-4)
        self.assertEqual(common["tuning_budget"], 0)
        self.assertIn("omit L1", common["regularization_note"])
        self.assertIn("full accumulated", common["marina_upload_note"])
        self.assertEqual(common["bn_policy"], {"test_placeholder": True})

    def test_evaluation_rounds_include_zero_and_final(self):
        self.assertEqual(self.common()["evaluation_rounds"], list(range(0, 1001, 10)))
        self.assertEqual(self.common(self.args("--rounds", "23"))["evaluation_rounds"], [0, 10, 20, 23])

    def test_communication_and_target_interfaces(self):
        args = self.args("--no-record-comm-curve", "--target-accuracies", "0.6", "0.8")
        common = self.common(args)
        self.assertFalse(common["record_comm_curve"])
        self.assertEqual(common["target_accuracies"], [0.6, 0.8])
        self.assertIn("(1/n)", common["communication_formula"])
        self.assertIn("initialization", common["communication_scope"])
        self.rejected("--target-accuracies", "1.2")
        self.rejected("--target-accuracies", "0.6", "0.6")

    def test_empty_output_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(self.ns["validate_output_directory"](Path(temporary)), "empty")

    def test_unknown_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "old_results.txt"
            marker.write_bytes(b"preserve me")
            with self.assertRaises(FileExistsError):
                self.ns["validate_output_directory"](root)
            self.assertEqual(marker.read_bytes(), b"preserve me")

    def test_lock_is_never_automatically_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lock = root / ".run.lock"
            lock.write_text("12345\n", encoding="ascii")
            with self.assertRaises(FileExistsError):
                self.ns["validate_output_directory"](root)
            self.assertEqual(lock.read_text(encoding="ascii"), "12345\n")

    def test_partition_prepared_is_allowed_but_partial_pair_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "partition.npz").write_bytes(b"placeholder bytes")
            with self.assertRaises(FileExistsError):
                self.ns["validate_output_directory"](root)
            (root / "partition.meta.json").write_text("{}", encoding="utf-8")
            self.assertEqual(self.ns["validate_output_directory"](root), "partition_prepared")

    def test_old_ablation_manifest_is_rejected_and_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "manifest.json"
            text = json.dumps(dict(schema="cifar10_resnet20_ablation_v1", protocol_sha256="abc"))
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self.ns["validate_output_directory"](root)
            self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_baseline_manifest_needs_both_partition_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps(dict(
                schema="cifar10_resnet20_baselines_v1", protocol_sha256="abc")), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self.ns["validate_output_directory"](root)
            (root / "partition.npz").write_bytes(b"placeholder bytes")
            (root / "partition.meta.json").write_text("{}", encoding="utf-8")
            self.assertEqual(self.ns["validate_output_directory"](root), "existing_manifest")

    def test_source_hashes_include_original_algorithm_snapshots(self):
        hashes = self.ns["source_hashes"]()
        for name in ("BR_CSGD", "BR_DIANA", "ByzVR_MARINA", "ByzEF21_SGDM", "ByzEF21MProx"):
            self.assertIn("original_sources/" + name + ".py", hashes)
        self.assertIn("run_experiments.py", hashes)
        self.assertIn("baseline_core.py", hashes)
        self.assertTrue(all(len(value) == 64 for value in hashes.values()))

    def test_invalid_hyperparameters_are_rejected(self):
        self.rejected("--gamma", "nan")
        self.rejected("--diana-alpha", "0")
        self.rejected("--prob-full", "1.1")
        self.rejected("--compress-ratio", "0")
        self.rejected("--n-byzantine", "8")


if __name__ == "__main__":
    unittest.main(verbosity=2)

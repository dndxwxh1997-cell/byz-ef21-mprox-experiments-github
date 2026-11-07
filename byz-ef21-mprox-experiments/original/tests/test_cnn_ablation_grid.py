"""CPU-free reader/schema regressions for the CNN eight-group verifier."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from verify_cnn_ablation_grid import (
    AGGREGATORS, ATTACKS, GROUP_EXPERIMENT, GridGroupVerifier, GridVerifier,
    group_identity, safe_artifact,
)
from verify_component_original_main import expected_original_config
from verify_component_pilot import sha256
from replay_cnn_ablation_grid import (
    MNIST_SHA256, REFERENCE_PARTITION_DIGEST, REFERENCE_REPLAY_SHA256,
    certified_replay, preflight,
)


SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("old_cnn_reader_fixtures", SOURCE / "tests" / "test_cnn_component_protocol.py")
old_fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_fixtures)


def temporary_directory():
    root = SOURCE / ".cache" / "grid_reader_tests"
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(root))


def fixture(out, aggregator="RFA", attack="SF"):
    old = old_fixtures.fixture(out)
    data = copy.deepcopy(old.results)
    p = data["protocol"]
    p.update(experiment=GROUP_EXPERIMENT, aggregator=aggregator, attack_name=attack,
             attack="compressed_message_" + attack, lf_semantics="original_message_proxy")
    config = expected_original_config(p["batch_size"], p["attack_num"])
    config.update(robust_agg=AGGREGATORS[aggregator], attack_type=ATTACKS[attack])
    p["original_main_config"] = config
    data["runtime"] = dict(history_cpu=True)
    old.input.write_text(json.dumps(data), encoding="utf-8")
    return GridGroupVerifier(old.input)


class GridReaderTests(unittest.TestCase):
    def test_all_eight_group_protocols_are_accepted(self):
        for aggregator in AGGREGATORS:
            for attack in ATTACKS:
                with self.subTest(aggregator=aggregator, attack=attack), temporary_directory() as directory:
                    verifier = fixture(Path(directory), aggregator, attack)
                    verifier.verify_protocol_and_split()
                    self.assertEqual(verifier.failure_count, 0, verifier.failures)
                    self.assertEqual(verifier.protocol["aggregator"], aggregator)
                    self.assertEqual(verifier.protocol["attack_name"], attack)

    def test_config_cannot_change_more_than_aggregator_and_attack(self):
        with temporary_directory() as directory:
            verifier = fixture(Path(directory))
            verifier.protocol["original_main_config"]["gamma"] = 0.02
            verifier.verify_protocol_and_split()
            self.assertGreater(verifier.failure_count, 0)

    def test_ipm_strength_remains_original(self):
        with temporary_directory() as directory:
            verifier = fixture(Path(directory), "RFA", "IPM")
            verifier.protocol["attack_strength"] = 0.2
            verifier.verify_protocol_and_split()
            self.assertGreater(verifier.failure_count, 0)

    def test_label_flip_must_disclose_proxy(self):
        with temporary_directory() as directory:
            verifier = fixture(Path(directory), "CWTM", "LF")
            verifier.protocol["lf_semantics"] = "actual_label_remapping"
            verifier.verify_protocol_and_split()
            self.assertGreater(verifier.failure_count, 0)

    def test_cpu_history_disclosure_is_required(self):
        with temporary_directory() as directory:
            verifier = fixture(Path(directory))
            verifier.results["runtime"]["history_cpu"] = False
            verifier.verify_protocol_and_split()
            self.assertGreater(verifier.failure_count, 0)

    def test_text_log_accepts_requested_group_and_rejects_other_attack(self):
        with temporary_directory() as directory:
            out = Path(directory)
            verifier = fixture(out, "RFA", "ALIE")
            run = verifier.results["final_runs"]["42"]["full"]
            config = dict(verifier.protocol["original_main_config"], variant="full", data_seed=42,
                          compression_seed=1000000 + 42 * verifier.protocol["clients"])
            run.update(text_log="raw.log", timing=dict(total_seconds=1), final_parameter_sha256="test")
            header = dict(phase="final", seed=42, rounds=3, config=config)
            trailer = dict(status="complete", timing=run["timing"], final_parameter_sha256="test")
            def save():
                with (out / "raw.log").open("w", encoding="utf-8") as stream:
                    for row in [header] + run["metrics"] + [trailer]:
                        stream.write(json.dumps(row) + "\n")
            save()
            verifier.compare_text_log(run, run["metrics"], "final", 3, "fixture")
            self.assertEqual(verifier.failure_count, 0, verifier.failures)
            config["attack_type"] = "ipm"
            save()
            verifier.compare_text_log(run, run["metrics"], "final", 3, "fixture")
            self.assertGreater(verifier.failure_count, 0)

    def test_legacy_cwtm_ipm_identity_is_readable(self):
        self.assertEqual(group_identity(dict(aggregator="CWTM", attack="compressed_message_IPM")), ("CWTM", "IPM"))

    def test_artifact_cannot_escape_result_root(self):
        with temporary_directory() as directory:
            with self.assertRaises(ValueError):
                safe_artifact(Path(directory), "../outside.csv")

    def test_hash_map_rejects_changed_file(self):
        with temporary_directory() as directory:
            out = Path(directory)
            path = out / "grid.json"
            path.write_text("{}", encoding="utf-8")
            verifier = GridVerifier(path)
            expected = sha256(path)
            verifier.hash_map({str(path): expected}, "fixture")
            self.assertEqual(verifier.failure_count, 0)
            path.write_text('{"changed":true}', encoding="utf-8")
            # Cache is per verification pass; a new pass re-reads the file.
            verifier = GridVerifier(path)
            verifier.hash_map({str(path): expected}, "fixture")
            self.assertEqual(verifier.failure_count, 1)


class FinalReplayReaderTests(unittest.TestCase):
    def test_incomplete_result_is_rejected_before_torch_import(self):
        with temporary_directory() as directory:
            path = Path(directory) / "incomplete.json"
            path.write_text(json.dumps(dict(status="running", protocol={})), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training is incomplete"):
                preflight(path)

    def test_independent_core_is_an_unchanged_copy_of_prior_replay(self):
        old_path = SOURCE.parent / "runs_cnn_component_ablation" / "replay_cnn_final_metrics.py"
        old_source = old_path.read_text(encoding="utf-8")
        core = old_source[old_source.index("def make_model(torch):"):old_source.index("def main(argv=None):")]
        self.assertIn(core, (SOURCE / "replay_cnn_ablation_grid.py").read_text(encoding="utf-8"))
        self.assertEqual(sha256(old_path), REFERENCE_REPLAY_SHA256)

    def test_original_replay_certificate_is_still_valid_without_evaluation(self):
        out = SOURCE.parent / "runs_cnn_component_ablation" / "mnist_cnn_cwtm_ipm"
        report = certified_replay(out / "cnn_component_results.json", out / "final_metrics_replay.json", old=True)
        self.assertEqual(report["passed_run_count"], 20)
        data = json.loads((out / "cnn_component_results.json").read_text(encoding="utf-8"))
        self.assertEqual(data["protocol"]["final_partition_sha256"], REFERENCE_PARTITION_DIGEST)
        self.assertEqual({name.replace("\\", "/"): value for name, value in data["protocol"]["data_file_sha256"].items()}, MNIST_SHA256)


if __name__ == "__main__":
    unittest.main()

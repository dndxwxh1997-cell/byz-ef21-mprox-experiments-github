"""Read-only verification of the original-SGDM Polyak replacement experiment.

All raw log, checkpoint, L1-objective and mechanism checks are inherited from
the existing fixed-original-main verifier. Extra checks certify the 15 copied
controls and pairing of the five newly trained Polyak runs with their source.
This script writes only fresh report/summary files in the new experiment.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from verify_component_original_main import (
    OriginalMainVerifier, FIXED_SETTING, OUTPUT_NAMES, SOURCE, VARIANTS, SEEDS,
)
from verify_component_pilot import read_json, sha256


EXPERIMENT = "original_sgdm_polyak_component_ablation_v1"
MOMENTUM_CONVENTION = "original_sgdm_history_beta"
MOMENTUM_FORMULA = "v_next = beta * v_old + (1 - beta) * grad_next"
REUSED_VARIANTS = ("full", "subgradient", "random_contractive")
ARTIFACT_KEYS = (
    "csv_log", "text_log", "compression_client_log", "gradient_log",
    "final_checkpoint", "sampled_output_checkpoint",
)


class SGDMPolyakVerifier(OriginalMainVerifier):
    def verify_hashes(self):
        super().verify_hashes()
        frozen = self.results.get("source_hashes", {})
        names = {Path(path).name for path in frozen}
        for name in ("train_component_sgdm_polyak.py", "sgdm_polyak_ablation.py", "ByzEF21_SGDM.py"):
            self.check(name in names, "Replacement source absent from frozen map/" + name, "frozen_sources")

    def verify_protocol_and_split(self):
        p = self.protocol
        self.check(p.get("experiment") == EXPERIMENT, "Wrong SGDM replacement experiment identity", "protocol")
        self.check(p.get("momentum_convention") == MOMENTUM_CONVENTION,
                   "Wrong Polyak beta convention", "momentum")
        self.check(p.get("momentum_formula") == MOMENTUM_FORMULA,
                   "Wrong Polyak update formula", "momentum")
        self.close(p.get("polyak_history_weight"), 0.1, "History weight", "momentum")
        self.close(p.get("polyak_fresh_gradient_weight"), 0.9, "Fresh-gradient weight", "momentum")
        self.check(p.get("retrained_variants") == ["polyak"], "Incorrect newly trained variants", "provenance")
        self.check(p.get("reused_variants") == list(REUSED_VARIANTS), "Incorrect copied controls", "provenance")
        # Reuse all frozen fixed-setting/split checks. Only the identity differs;
        # use an in-memory copy, without altering the loaded or saved manifest.
        normalized = copy.deepcopy(p)
        normalized["experiment"] = "fixed_original_main_component_ablation_v1"
        self.protocol = normalized
        try:
            super().verify_protocol_and_split()
        finally:
            self.protocol = p

    def verify_provenance(self):
        p = self.protocol
        source_path = Path(p["source_results_path"]).resolve()
        self.check(source_path.is_file() and sha256(source_path) == p["source_results_sha256"],
                   "Source result manifest hash differs", "provenance")
        self.check(source_path.parent != self.out, "Source and destination directories must differ", "provenance")
        source = read_json(source_path)
        report_path = source_path.parent / "validation_report.json"
        self.check(report_path.is_file() and sha256(report_path) == p["source_validation_report_sha256"],
                   "Original verification report hash differs", "provenance")
        report = read_json(report_path)
        self.check(report.get("status") == "passed" and report.get("failure_count") == 0,
                   "Source experiment has no passing verification", "provenance")
        self.check(report.get("input_sha256") == p["source_results_sha256"],
                   "Source report does not certify this source manifest", "provenance")
        self.check(source.get("status") == "complete", "Source experiment is incomplete", "provenance")
        protected = self.results.get("protected_files", {})
        for path in (source_path, report_path):
            self.check(protected.get(str(path)) == sha256(path),
                       "Source manifest/report is not protected/" + path.name, "provenance")
        for key, value in source["protocol"].items():
            if key not in ("experiment", "source_sha256"):
                self.check(p.get(key) == value, "Original protocol changed/" + key, "provenance")
        old_partition = source_path.parent / source["protocol"]["partition_file"]
        self.check(sha256(self.path(p["partition_file"])) == sha256(old_partition),
                   "Partition file is not a byte-for-byte source copy", "provenance")
        copied, trained = 0, 0
        expected_files = {}
        for seed in SEEDS:
            for variant in VARIANTS:
                run = self.results["final_runs"][str(seed)][variant]
                old = source["final_runs"][str(seed)][variant]
                label = "seed={}/{}".format(seed, variant)
                self.check(run.get("initialization_sha256") == old["initialization_sha256"],
                           "Source initialization pairing differs/" + label, "provenance")
                if variant == "polyak":
                    trained += 1
                    self.check(run.get("origin") == "new_training", "Polyak was not newly trained/" + label, "provenance")
                    self.check(run.get("setting") == old["setting"], "Retraining changed shared settings/" + label, "provenance")
                    # Initialization includes minibatch estimators: its observable
                    # objective/accuracy/gradient diagnostics must also be paired.
                    old0, new0 = old["metrics"][0], run["metrics"][0]
                    for key in ("train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy", "test_ce"):
                        self.close(new0[key], old0[key], "Source initial metric/" + label + "/" + key, "provenance")
                    self.check(run["grad_diagnostics"][0] == old["grad_diagnostics"][0],
                               "Initial gradient estimates are not paired/" + label, "provenance")
                    continue
                copied += 1
                self.check(run.get("origin") == "reused_verified", "Control provenance differs/" + label, "provenance")
                self.check(run.get("source_run_manifest") == str(source_path)
                           and run.get("source_run_seed") == seed
                           and run.get("source_run_variant") == variant,
                           "Control source run identity differs/" + label, "provenance")
                for key, value in old.items():
                    if key not in ARTIFACT_KEYS:
                        self.check(run.get(key) == value, "Copied run metadata changed/" + label + "/" + key, "provenance")
                artifact_map = run.get("reused_artifacts", {})
                self.check(set(artifact_map) == set(ARTIFACT_KEYS), "Copied artifact inventory differs/" + label, "provenance")
                for key in ARTIFACT_KEYS:
                    original = (source_path.parent / old[key]).resolve()
                    target = self.path(run[key])
                    expected_hash = sha256(original)
                    self.check(target.is_file() and sha256(target) == expected_hash,
                               "Copied artifact bytes differ/" + label + "/" + key, "provenance")
                    entry = dict(source_path=str(original), sha256=expected_hash)
                    self.check(artifact_map.get(key) == entry,
                               "Copied artifact certificate differs/" + label + "/" + key, "provenance")
                    expected_files[run[key]] = entry
                    self.counts["reused_artifact_files"] += 1
        self.check(self.results.get("reused_file_manifest") == expected_files,
                   "Top-level copied file manifest differs", "provenance")
        self.check(copied == 15 and trained == 5, "Expected 15 verified copies and 5 newly trained runs", "provenance")
        self.counts["reused_verified_runs"] = copied
        self.counts["new_training_runs"] = trained
        self.evidence["run_provenance"] = dict(
            source_results=str(source_path), source_results_sha256=p["source_results_sha256"],
            reused_verified_runs=copied, new_training_runs=trained,
            copied_artifacts=len(expected_files), paired_source_initializations=20,
        )

    def verify(self):
        super().verify()
        self.verify_provenance()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    verifier = SGDMPolyakVerifier(args.input)
    existing = [name for name in OUTPUT_NAMES if (verifier.out / name).exists()]
    if existing:
        parser.error("Verification never overwrites existing outputs: " + ", ".join(existing))
    try:
        verifier.verify()
    except Exception as error:
        verifier.check(False, "Verification stopped: {!r}".format(error), "exception")
    passed = verifier.failure_count == 0
    if passed:
        verifier.write_summaries()
    report = dict(
        status="passed" if passed else "failed", smoke=verifier.smoke,
        fixed_original_main_settings=True, tuning_budget=0,
        momentum_convention=MOMENTUM_CONVENTION, momentum_formula=MOMENTUM_FORMULA,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        input=str(verifier.input), input_sha256=sha256(verifier.input),
        verifier_sha256=sha256(Path(__file__)),
        verifier_dependencies_sha256={name: sha256(SOURCE / name) for name in
                                    ("verify_component_original_main.py", "verify_component_pilot.py")},
        elapsed_seconds=time.perf_counter() - started,
        total_checks=sum(verifier.checks.values()), checks_by_category=dict(verifier.checks),
        failure_count=verifier.failure_count, failures=verifier.failures,
        warnings=verifier.warnings, counts=dict(verifier.counts), evidence=verifier.evidence,
        summary_files=list(OUTPUT_NAMES[1:]) if passed else [],
        limitations=[
            "Only the five changed Polyak runs are newly trained; the 15 unchanged controls are verified byte-for-byte copies.",
            "Intermediate gradient vectors are not saved; recorded per-client aggregations and final xT checkpoints are verified.",
            "Legacy storm_vs_polyak_delta diagnostics in copied controls retain their original EMA reference, not the new SGDM convention.",
        ],
    )
    with (verifier.out / OUTPUT_NAMES[0]).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(status=report["status"], checks=report["total_checks"],
                          failures=report["failure_count"], counts=report["counts"],
                          report=str(verifier.out / OUTPUT_NAMES[0]))))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

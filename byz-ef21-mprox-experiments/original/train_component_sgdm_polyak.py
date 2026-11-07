"""Replace only Polyak's beta convention and retrain its five paired seeds.

Keep every old experiment read-only. Copy the 15 unchanged paired runs with
verified provenance; train five Polyak runs with the original SGDM update,
while keeping the MPROX proximal step and every other experiment setting.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from train_component_original_main import hash_file, verify_hashes, source_hashes as old_source_hashes
from train_component_ablation import load_data, parameter_hash, seed_everything
from train_component_pilot import make_data
from train_momentum_ablation import digest, write_json


SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
NEW_ROOT = BASE / "runs_component_sgdm_polyak"
REFERENCE_ROOT = BASE / "runs_component_original_main"
VARIANTS = ("full", "polyak", "subgradient", "random_contractive")
REUSED = ("full", "subgradient", "random_contractive")
ARTIFACT_KEYS = ("csv_log", "text_log", "compression_client_log", "gradient_log",
                 "final_checkpoint", "sampled_output_checkpoint")
NEW_FILES = {
    "train_component_sgdm_polyak.py", "plot_component_sgdm_polyak.py",
    "write_component_sgdm_polyak_notes.py", "verify_component_sgdm_polyak.py",
    "framework/federated/sgdm_polyak_ablation.py", "tests/test_sgdm_polyak_ablation.py",
    "tests/test_component_sgdm_polyak_protocol.py",
}


def protected_files():
    paths = [path for path in SOURCE.rglob("*")
             if path.is_file() and path.suffix in (".py", ".json", ".tex", ".ipynb")
             and "__pycache__" not in path.parts and ".cache" not in path.parts
             and path.relative_to(SOURCE).as_posix() not in NEW_FILES]
    for directory in BASE.iterdir():
        if directory.is_dir() and directory.name not in (
                "datasets", "py39_env", SOURCE.name, ".idea", NEW_ROOT.name):
            paths.extend(path for path in directory.rglob("*") if path.is_file()
                         and "__pycache__" not in path.parts)
    return {str(path.resolve()): hash_file(path) for path in sorted(set(paths))}


def source_hashes():
    hashes = old_source_hashes()
    for name in ("train_component_sgdm_polyak.py", "framework/federated/sgdm_polyak_ablation.py",
                 "framework/federated/ByzEF21_SGDM.py"):
        hashes[str((SOURCE / name).resolve())] = hash_file(SOURCE / name)
    return hashes


def read_reference(path, smoke):
    path = path.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    report_path = path.parent / "validation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (data.get("status") != "complete" or data["protocol"].get("smoke") != smoke
            or report.get("status") != "passed" or report.get("failure_count") != 0
            or report.get("input_sha256") != hash_file(path)):
        raise ValueError("Reference must be a completed, verified matching original-main experiment")
    p = data["protocol"]
    if (p["experiment"] != "fixed_original_main_component_ablation_v1"
            or p["final_seeds"] != [42, 43, 44, 45, 46]
            or p["shared_setting"] != dict(id="original_main", purpose="fixed_original_main_no_tuning",
                                          gamma=0.01, beta=0.1, prox_lam=1e-4, compress_ratio=0.1)):
        raise ValueError("Reference has different settings")
    verify_hashes(data["source_hashes"])
    for seed in p["final_seeds"]:
        group = data["final_runs"][str(seed)]
        if (set(group) != set(VARIANTS) or any(r["status"] != "complete" for r in group.values())
                or len({r["initialization_sha256"] for r in group.values()}) != 1):
            raise ValueError("Incomplete or unpaired reference")
    return data, report_path


def copy_exclusive(source, destination, expected_hash=None):
    expected_hash = expected_hash or hash_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if hash_file(destination) != expected_hash:
            raise ValueError("Existing destination differs: " + str(destination))
    else:
        with source.open("rb") as read, destination.open("xb") as write:
            shutil.copyfileobj(read, write)
    if hash_file(destination) != expected_hash or hash_file(source) != expected_hash:
        raise RuntimeError("Source or copy hash differs: " + str(source))
    return expected_hash


def reuse_run(original, source_manifest, out):
    reused = copy.deepcopy(original)
    reused.update(origin="reused_verified", source_run_manifest=str(source_manifest),
                  source_run_seed=original["seed"], source_run_variant=original["variant"],
                  reused_artifacts={})
    for key in ARTIFACT_KEYS:
        relative = Path(original[key])
        source = (source_manifest.parent / relative).resolve()
        destination = (out / relative).resolve()
        if source_manifest.parent not in source.parents or out not in destination.parents:
            raise ValueError("Unsafe reference artifact path")
        value = copy_exclusive(source, destination)
        reused["reused_artifacts"][key] = dict(source_path=str(source), sha256=value)
    return reused


def run(args, out, reference_path):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HOME", str(SOURCE / ".cache" / "huggingface"))
    import numpy as np
    import torch
    from model import Linear
    from framework.federated.sgdm_polyak_ablation import run_one_sgdm_polyak
    reference, report_path = read_reference(reference_path, args.smoke)
    p = reference["protocol"]
    torch.set_num_threads(p["threads"])
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    result_path = out / "sgdm_polyak_results.json"
    if result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        protected, frozen = results["protected_files"], results["source_hashes"]
        verify_hashes(protected)
        verify_hashes(frozen)
    else:
        protected, frozen = protected_files(), source_hashes()
        results = None
    protocol = copy.deepcopy(p)
    protocol.update(
        experiment="original_sgdm_polyak_component_ablation_v1",
        momentum_convention="original_sgdm_history_beta",
        momentum_formula="v_next = beta * v_old + (1 - beta) * grad_next",
        polyak_history_weight=0.1, polyak_fresh_gradient_weight=0.9,
        source_results_path=str(reference_path), source_results_sha256=hash_file(reference_path),
        source_validation_report_sha256=hash_file(report_path),
        retrained_variants=["polyak"], reused_variants=list(REUSED),
        new_training_run_count=5, verified_reused_run_count=15,
        diagnostic_reference_note=(
            "Reused storm_vs_polyak_delta retains its original fresh-gradient-beta EMA reference "
            "(history 0.9, fresh 0.1); it is not the new SGDM estimator difference and is not plotted. "
            "Estimator MSE, compression error and tracking error are measured and comparable."),
        source_sha256={str(Path(name).relative_to(SOURCE)): value for name, value in frozen.items()},
    )
    if results is not None and results["protocol"] != protocol:
        raise ValueError("Protocol differs; use a fresh output directory")
    if results is not None and results["status"] == "complete":
        return result_path
    if results is None:
        labels = copy.deepcopy(reference["variants"])
        labels["polyak"] = "Polyak (original SGDM beta=0.1)"
        results = dict(status="running", protocol=protocol, variants=labels,
                       protected_files=protected, source_hashes=frozen, final_runs={},
                       reused_file_manifest={}, created_unix=time.time())
    results["runtime"] = dict(device=str(device), device_name=torch.cuda.get_device_name(device)
                              if device.type == "cuda" else "CPU", python=sys.version,
                              numpy=np.__version__, torch=torch.__version__)
    write_json(result_path, results)
    write_json(out / "protected_original_files.json", protected)
    partition_source = reference_path.parent / p["partition_file"]
    copy_exclusive(partition_source, out / p["partition_file"])
    partition = json.loads(partition_source.read_text(encoding="utf-8"))
    if digest(partition) != p["final_partition_sha256"]:
        raise ValueError("Reference partition hash differs")
    indices = partition["client_indices"]
    # The source run loop stays byte-for-byte unchanged; use its original args.
    shared = SimpleNamespace(
        clients=p["clients"], attack_num=p["attack_num"], batch_size=p["batch_size"],
        data_ceil=p["training_pool_size"], test_ceil=p["test_size"],
        data_root=Path(p["data_root"]), download=False, diagnostic_every=p["diagnostic_every"],
        eval_batch_size=p["eval_batch_size"], log_every=p["diagnostic_every"],
    )
    verify_hashes({str(shared.data_root / name): value for name, value in p["data_file_sha256"].items()})
    features, labels, test_x, test_y = load_data(shared, torch)
    datasets, local, objective = make_data(indices, features, labels, p["attack_num"], torch, device)
    evaluation = test_x.to(device), test_y.to(device)
    for seed in p["final_seeds"]:
        group = results["final_runs"].setdefault(str(seed), {})
        for variant in REUSED:
            if variant not in group:
                group[variant] = reuse_run(reference["final_runs"][str(seed)][variant], reference_path, out)
                for key, item in group[variant]["reused_artifacts"].items():
                    results["reused_file_manifest"][group[variant][key]] = item
        write_json(result_path, results)
        previous = group.get("polyak", {})
        if previous.get("status") == "complete":
            continue
        seed_everything(seed, np, torch)
        model = Linear(input_size=784, output_size=10)
        if parameter_hash(model) != reference["final_runs"][str(seed)]["full"]["initialization_sha256"]:
            raise RuntimeError("New Polyak initial model differs from its paired reference")
        print("NEW TRAINING seed={}: Polyak v=0.1*v_old+0.9*grad; all other settings fixed".format(seed), flush=True)
        run_record = run_one_sgdm_polyak(
            shared, "final", dict(p["shared_setting"], variant="polyak"), seed,
            model, datasets, local, objective, evaluation, p["final_rounds"], device,
            out, previous.get("attempt", 0) + 1, np, torch)
        run_record.update(origin="new_training", source_run_manifest=str(reference_path),
                          source_run_seed=seed, source_run_variant="polyak")
        group["polyak"] = run_record
        write_json(result_path, results)
        if run_record["status"] != "complete":
            raise RuntimeError("New Polyak run failed; logs retained: " + run_record["error"])
    verify_hashes(protected)
    verify_hashes(frozen)
    results.update(status="complete", protected_original_files_unchanged=True,
                   new_training_run_count=5, verified_reused_run_count=15, completed_unix=time.time())
    write_json(result_path, results)
    return result_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args(argv)
    name = "smoke" if args.smoke else "mnist_linear_cwtm_ipm"
    out = (args.out or NEW_ROOT / name).resolve()
    reference = (args.reference or REFERENCE_ROOT / name / "original_main_results.json").resolve()
    if NEW_ROOT.resolve() not in out.parents:
        raise ValueError("--out must be a new subdirectory of " + str(NEW_ROOT))
    if out.exists() and any(out.iterdir()) and not (out / "sgdm_polyak_results.json").exists():
        raise ValueError("Nonempty output has no experiment manifest; use a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    path = run(args, out, reference)
    print("Results: " + str(path), flush=True)
    if not args.no_plot and not (out / "sgdm_polyak_ablation_performance.pdf").exists():
        subprocess.run([sys.executable, str(SOURCE / "plot_component_sgdm_polyak.py"),
                        "--input", str(path)], check=True)
    return path


if __name__ == "__main__":
    main()

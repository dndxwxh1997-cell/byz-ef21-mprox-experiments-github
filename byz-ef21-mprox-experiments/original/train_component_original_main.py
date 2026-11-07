"""Run four component ablations using fixed original-main settings, without tuning.

Reuses the existing instrumented run loop; never launches the pilot or edits
the main experiment. Five paired seeds share one saved IID allocation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train_component_ablation import VARIANT_LABELS, load_data, seed_everything
from train_component_pilot import make_data, run_one, diagnostic_rounds
from train_momentum_ablation import digest, get_partition, write_json


SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
NEW_ROOT = BASE / "runs_component_original_main"
NEW_FILES = (
    "train_component_original_main.py", "verify_component_original_main.py",
    "plot_component_original_main.py", "write_component_original_main_notes.py",
    "tests/test_component_original_main.py",
)


def hash_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_hashes():
    names = (
        "train_component_original_main.py", "train_component_pilot.py",
        "train_component_ablation.py", "train_momentum_ablation.py",
        "component_pilot_metrics.py", "train_comparison.py",
        "framework/federated/ByzEF21MProx.py", "framework/federated/component_ablation.py",
        "framework/federated/instrumented_component_ablation.py", "model/linear.py",
        "utils/dataset.py",
    )
    return {str((SOURCE / name).resolve()): hash_file(SOURCE / name) for name in names}


def protected_files():
    """Snapshot old source, results, figures and saved models; skip environments/data."""
    paths = [path for path in SOURCE.rglob("*")
             if path.is_file() and path.suffix in (".py", ".ipynb", ".json", ".tex")
             and "__pycache__" not in path.parts and ".cache" not in path.parts
             and path.relative_to(SOURCE).as_posix() not in NEW_FILES]
    for directory in BASE.iterdir():
        if (directory.is_dir() and directory.name not in
                ("datasets", "py39_env", SOURCE.name, ".idea", NEW_ROOT.name)):
            paths.extend(path for path in directory.rglob("*") if path.is_file())
    return {str(path.resolve()): hash_file(path) for path in sorted(set(paths))}


def verify_hashes(expected):
    for name, value in expected.items():
        if not Path(name).is_file() or hash_file(name) != value:
            raise RuntimeError("Protected or frozen source file changed: " + name)


def fixed_setting(original_config):
    # Read, rather than duplicate, hyperparameters from the original main entry.
    return dict(id="original_main", purpose="fixed_original_main_no_tuning",
                **{key: original_config[key] for key in
                   ("gamma", "beta", "prox_lam", "compress_ratio")})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data_root", type=Path, default=BASE / "datasets")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="3-round implementation check only")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args(argv)
    # Task sizes match the saved original main linear experiment (exp7/exp9).
    # Seeds 45/46 are added to satisfy the requested five paired repetitions.
    args.clients, args.attack_num, args.batch_size = 20, 9, 10
    args.data_ceil, args.test_ceil, args.final_rounds = 10000, 1000, 1000
    args.diagnostic_every, args.log_every, args.eval_batch_size = 100, 100, 8192
    if args.smoke:
        args.clients, args.attack_num = 4, 1
        args.data_ceil, args.test_ceil, args.final_rounds = 256, 128, 3
        args.diagnostic_every, args.log_every = 1, 3
    if args.threads < 1:
        parser.error("threads must be positive")
    return args


def validate_output(out):
    # An arbitrary --out must not allow overwriting any historical results.
    if NEW_ROOT.resolve() not in out.parents:
        raise ValueError("--out must be a new experiment subdirectory of " + str(NEW_ROOT))
    if out.exists() and any(out.iterdir()) and not (out / "original_main_results.json").is_file():
        raise ValueError("Nonempty output has no matching experiment manifest; choose a new subdirectory.")


def run(args, out):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HOME", str(SOURCE / ".cache" / "huggingface"))
    import numpy as np
    import torch
    from model import Linear
    from train_comparison import make_config
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    original = make_config("Byz-EF21-MPROX", "CWTM", "IPM", args.batch_size, args.attack_num)
    setting = fixed_setting(original)
    result_path = out / "original_main_results.json"
    if result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        protected = results["protected_files"]
        frozen = results["source_hashes"]
        verify_hashes(protected)
        verify_hashes(frozen)
    else:
        protected, frozen = protected_files(), source_hashes()
        results = None
    features, labels, test_x, test_y = load_data(args, torch)
    indices, partition_hash = get_partition(out / "client_partition.json", len(features),
                                            args.clients, 42, np)
    reference = BASE / "runs" / "exp7" / "experiment_results.json"
    reference_config = json.loads(reference.read_text(encoding="utf-8"))["config"]
    if not args.smoke:
        for key, expected in (("dataset", "mnist"), ("model", "linear"),
                              ("epochs", args.final_rounds), ("clients", args.clients),
                              ("batch_size", args.batch_size), ("attack_num", args.attack_num),
                              ("data_ceil", len(features)), ("test_ceil", len(test_y))):
            if reference_config.get(key) != expected:
                raise ValueError("Saved original task differs: " + key)
    protocol = dict(
        experiment="fixed_original_main_component_ablation_v1", smoke=args.smoke,
        dataset="MNIST", model="linear", aggregator="CWTM", attack="compressed_increment_IPM",
        attack_strength=0.1, clients=args.clients, attack_num=args.attack_num,
        batch_size=args.batch_size, training_pool_size=len(features), test_size=len(test_y),
        original_main_config=original, shared_setting=setting, tune_budget=0,
        tuning_budget_per_variant=0, final_seeds=[42, 43, 44, 45, 46],
        final_rounds=args.final_rounds, diagnostic_every=args.diagnostic_every,
        final_diagnostic_rounds=diagnostic_rounds(args.final_rounds, args.diagnostic_every),
        partition_file="client_partition.json", partition_seed=42,
        final_partition_sha256=partition_hash, final_samples_per_client=list(map(len, indices)),
        partition_rule="independent uniform sampling without replacement within each client; overlap across clients allowed",
        historical_partition_recovered=False, historical_hyperparameters_recorded=False,
        reference_source=str(SOURCE / "train_comparison.py"),
        reference_task_file=str(reference), reference_task_config=reference_config,
        mapping_step=0.01, near_zero_threshold=1e-5, L1_includes_bias=True,
        honest_initialization_all_clients=True, eval_batch_size=args.eval_batch_size,
        threads=args.threads, data_root=str(args.data_root.resolve()),
        data_file_sha256={str(path.relative_to(args.data_root)): hash_file(path)
                          for path in sorted((args.data_root / "MNIST" / "raw").glob("*"))
                          if path.is_file()},
        gradient_error_definition="mean_honest ||v_i-full_local_CE_gradient_i(x)||^2/d",
        compression_error_definition="sum_honest ||c_i-delta_i||^2 / sum_honest ||delta_i||^2",
        source_sha256={str(Path(name).relative_to(SOURCE)): value for name, value in frozen.items()},
    )
    if results is not None and results["protocol"] != protocol:
        raise ValueError("Immutable protocol differs; choose a fresh experiment directory")
    if results is None:
        results = dict(status="running", protocol=protocol, variants=VARIANT_LABELS,
                       protected_files=protected, source_hashes=frozen, final_runs={},
                       created_unix=time.time())
    results["runtime"] = dict(device=str(device), device_name=torch.cuda.get_device_name(device)
                              if device.type == "cuda" else "CPU", python=sys.version,
                              numpy=np.__version__, torch=torch.__version__)
    write_json(result_path, results)
    write_json(out / "protected_original_files.json", protected)
    datasets, local, objective = make_data(indices, features, labels, args.attack_num, torch, device)
    evaluation = test_x.to(device), test_y.to(device)
    print("FIXED ORIGINAL MAIN; NO TUNING: " + json.dumps(setting), flush=True)
    for seed_index, seed in enumerate(protocol["final_seeds"]):
        seed_everything(seed, np, torch)
        model = Linear(input_size=784, output_size=10)
        group = results["final_runs"].setdefault(str(seed), {})
        keys = list(VARIANT_LABELS)
        offset = seed_index % len(keys)
        for variant in keys[offset:] + keys[:offset]:
            previous = group.get(variant, {})
            if previous.get("status") == "complete":
                continue
            group[variant] = run_one(args, "final", dict(setting, variant=variant), seed,
                                     model, datasets, local, objective, evaluation,
                                     args.final_rounds, device, out,
                                     previous.get("attempt", 0) + 1, np, torch)
            write_json(result_path, results)
            if group[variant]["status"] != "complete":
                raise RuntimeError("Run failed; logs retained: " + group[variant]["error"])
    verify_hashes(protected)
    verify_hashes(frozen)
    results.update(status="complete", completed_unix=time.time(),
                   protected_original_files_unchanged=True)
    write_json(result_path, results)
    return result_path


def main(argv=None):
    args = parse_args(argv)
    out = (args.out or NEW_ROOT / ("smoke" if args.smoke else "mnist_linear_cwtm_ipm")).resolve()
    validate_output(out)
    out.mkdir(parents=True, exist_ok=True)
    path = run(args, out)
    print("Results: " + str(path), flush=True)
    if not args.no_plot:
        subprocess.run([sys.executable, str(SOURCE / "plot_component_original_main.py"),
                        "--input", str(path)], check=True)
    return path


if __name__ == "__main__":
    main()

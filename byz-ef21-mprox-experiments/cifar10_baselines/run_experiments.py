"""Standalone paired CIFAR-10/ResNet-20 comparison of five original methods.

Training starts only under main(). Communication is B_T = total uplink bits/n,
excluding initialization and downlink. Run this file on the training server.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from communication import CommunicationLedger, FirstObservedTargets
from baseline_core import BaselineEngine
from data_bn import (BN_POLICY, calibrate_bn_copy, cifar10_file_hashes,
                     evaluate_classifier, load_cifar10, make_calibration_indices,
                     make_client_loaders, make_partition, partition_arrays_sha256,
                     save_partition, sync_device)
from model_resnet20 import resnet20


HERE = Path(__file__).resolve().parent
METHODS = ["br_csgd", "br_diana", "byz_vr_marina", "byz_ef21_sgdm", "byz_ef21_mprox"]
METHOD_DEFAULT_GAMMA = dict(zip(METHODS, [0.005, 0.005, 0.005, 0.01, 0.01]))
REGULARIZATION_UPDATES = dict(zip(METHODS, ["none_in_original_main_override", "none_in_original_main_override", "l1_subgradient", "l1_subgradient", "l1_proximal"]))
AGGREGATORS = ["RFA", "CWTM"]
ATTACKS = ["SF", "IPM", "LF", "ALIE"]
METRICS = [
    "round", "train_objective", "train_ce", "l1_norm", "l1_penalty",
    "test_accuracy", "test_ce", "train_eval_samples", "test_eval_samples",
    "exact_zero_fraction", "wall_seconds", "accuracy_observed_wall_seconds", "algorithm_seconds",
    "bn_calibration_seconds", "test_seconds", "train_evaluation_seconds",
    "communication_B_T_bits", "communication_cumulative_total_bits",
    "communication_cumulative_honest_bits", "communication_cumulative_byzantine_bits",
]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    # Include the unchanged source snapshots used by the adapter at runtime.
    return {p.relative_to(HERE).as_posix(): file_hash(p)
            for p in sorted(HERE.rglob("*.py"))
            if "__pycache__" not in p.parts and "results" not in p.relative_to(HERE).parts}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_output_directory(out):
    """Recognize safe startup/resume states without deleting existing files.

    Partition preparation precedes manifest creation. A complete partition
    pair may therefore remain after an interrupted startup; paired_partition
    subsequently validates its bytes, indices and settings before reusing it.
    Unknown contents, incomplete pairs and locks are never removed or reused.
    """
    out = Path(out)
    entries = {path.name: path for path in out.iterdir()}
    lock = out / ".run.lock"
    if ".run.lock" in entries:
        raise FileExistsError(
            "Output lock exists: {}. Another run may still be active. "
            "Only after confirming it has stopped, remove this lock manually, "
            "or choose a NEW OUT directory.".format(lock))
    manifest_path = out / "manifest.json"
    if "manifest.json" in entries:
        if not manifest_path.is_file():
            raise FileExistsError("manifest.json is not a regular file: " + str(manifest_path))
        try:
            saved = read_json(manifest_path)
        except (OSError, ValueError) as error:
            raise FileExistsError("Cannot read existing manifest; preserve this directory and choose a NEW OUT: " + str(out)) from error
        if (not isinstance(saved, dict)
                or saved.get("schema") != "cifar10_resnet20_baselines_v1"
                or not isinstance(saved.get("protocol_sha256"), str)):
            raise FileExistsError("Directory belongs to another/unrecognized experiment; choose a NEW OUT: " + str(out))
        required = ("partition.npz", "partition.meta.json")
        if not all((out / name).is_file() for name in required):
            raise FileExistsError("Existing experiment has missing partition files; preserve it and choose a NEW OUT: " + str(out))
        return "existing_manifest"
    if not entries:
        return "empty"
    prepared = {"partition.npz", "partition.meta.json"}
    if set(entries) == prepared and all(path.is_file() for path in entries.values()):
        return "partition_prepared"
    names = ", ".join(sorted(entries))
    raise FileExistsError(
        "Output directory has no compatible manifest and contains: {}. "
        "No files were removed. Use a NEW directory, for example: "
        "CUDA_VISIBLE_DEVICES=0 OUT=results/cifar10_resnet20_baselines_run2 bash run_all.sh "
        "(choose an unused name). Directory: {}".format(names, out))


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        array = parameter.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, metadata):
    # State dicts include BN running buffers; never pickle the model object.
    state = {key: value.detach().cpu().clone()
             for key, value in model.state_dict().items()}
    with Path(path).open("xb") as stream:
        torch.save({"state_dict": state, "metadata": metadata}, stream)


def evaluation_loader(dataset, indices, batch_size, workers, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(dataset, indices.tolist()) if indices is not None else dataset,
                      batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=workers, generator=generator,
                      pin_memory=False)


def paired_partition(out, args, training_size):
    partitions = make_partition(training_size, args.n_clients, args.partition_seed)
    calibration = make_calibration_indices(partitions, args.n_byzantine,
                                           args.bn_calibration_size, args.calibration_seed)
    path = out / "partition.npz"
    if path.exists():
        metadata = read_json(path.with_suffix(".meta.json"))
        if file_hash(path) != metadata["npz_sha256"]:
            raise ValueError("Saved partition file changed")
        with np.load(str(path), allow_pickle=False) as saved:
            if (int(saved["partition_seed"]) != args.partition_seed
                    or int(saved["dataset_size"]) != training_size
                    or any(not np.array_equal(saved["client_{:03d}".format(i)], part)
                           for i, part in enumerate(partitions))
                    or not np.array_equal(saved["calibration_indices"], calibration)):
                raise ValueError("Existing data/calibration pairing differs")
        if metadata["partition_arrays_sha256"] != partition_arrays_sha256(partitions):
            raise ValueError("Saved partition-array hash differs")
    else:
        metadata = save_partition(path, partitions, args.partition_seed,
                                  training_size, calibration_indices=calibration)
    honest = np.concatenate(partitions[args.n_byzantine:])
    if args.train_eval_limit and args.train_eval_limit < len(honest):
        honest = np.random.default_rng(args.calibration_seed + 1).permutation(honest)[
            :args.train_eval_limit]
    return partitions, calibration, honest, metadata


def protocol(args, training_size, test_size, sources, data_hashes):
    return dict(
        model="CIFAR ResNet-20, BasicBlock [3,3,3], Option A", dataset="CIFAR10",
        train_size=training_size, test_size=test_size,
        preprocessing="ToTensor only; RGB 32x32; no augmentation or normalization",
        partition="balanced disjoint IID permutation; all training examples allocated",
        partition_seed=args.partition_seed, n_clients=args.n_clients,
        n_byzantine=args.n_byzantine, byzantine_client_ids=list(range(args.n_byzantine)),
        batch_size=args.batch_size, rounds=args.rounds, gamma_override=args.gamma,
        method_settings={method: dict(gamma=(args.gamma if args.gamma is not None else METHOD_DEFAULT_GAMMA[method]),
                                      compressor=("randk" if method in METHODS[:3] else "topk"),
                                      regularization_update=REGULARIZATION_UPDATES[method]) for method in args.methods},
        diana_alpha=args.diana_alpha, marina_prob_full=args.prob_full, marina_full_gradient_batch_size=64,
        beta=args.beta, l1_lambda=args.l1_lambda, compress_ratio=args.compress_ratio,
        compressor_formulas=dict(randk="(d/k)*v_j on a uniform size-k subset; unbiased; omega=d/k-1", topk="unscaled k largest absolute coordinates; alpha=k/d"),
        tuning_budget=0, dtype="float32", baseline_semantics="original train_comparison.py extended classes and make_config",
        regularization_note="BR-CSGD/BR-DIANA original main overrides omit L1; MARINA/SGDM apply L1 subgradient; MPROX uses L1 prox; logging CE+lambda*L1 for all does not change their updates",
        marina_upload_note="original source sends full accumulated g_new each round, even on Rand-k recurrence branches; count the actual post-attack estimator",
        evaluation_rounds=list(range(0, args.rounds + 1, args.eval_every))
        + ([] if args.rounds % args.eval_every == 0 else [args.rounds]),
        eval_every=args.eval_every, eval_batch_size=args.eval_batch_size,
        train_eval_limit=args.train_eval_limit,
        train_objective="calibrated inference-model CE on fixed honest-training indices + lambda*L1(all parameters including BN affine)",
        gradient_diagnostics="disabled: eval-BN full gradients are not train-BN stochastic-oracle gradients",
        bn_policy=BN_POLICY, bn_calibration_size=args.bn_calibration_size,
        bn_calibration_batch_size=args.bn_calibration_batch_size,
        calibration_seed=args.calibration_seed,
        communication_formula="B_T = (1/n) sum_{t=1}^T sum_{i in A_t} b_ti",
        communication_units="bits per total client; decimal Mbit/client = B_T/1e6 on figures",
        communication_scope="post-attack logical upload payload; all active clients including Byzantine; excludes initialization/downlink/framing/network overhead",
        communication_value_bits=32, communication_index_bits=32,
        communication_encoding=args.comm_encoding,
        communication_encoding_formula="adaptive=min(64*nnz,32*d); sparse=64*nnz; dense=32*d",
        communication_active_clients="all n clients each round in this experiment",
        record_comm_curve=args.record_comm_curve, target_accuracies=args.target_accuracies,
        target_rule="first evaluated accuracy >= target; no interpolation; no early stopping",
        wall_time_definition="wall_seconds ends after the complete evaluation; accuracy_observed_wall_seconds ends immediately after calibration/test and is used for targets; both include earlier evaluation/logging overhead and exclude shared data preparation; local simulation, not network latency",
        algorithm_time_definition="model/engine construction + initial gradient computation + numerical step timers; excludes evaluation and communication-count bookkeeping",
        device=args.device, threads=args.threads, loader_workers=args.loader_workers,
        eval_workers=args.eval_workers, deterministic=True,
        aggregators=args.aggregators, attacks=args.attacks, methods=args.methods,
        seeds=args.seeds, source_hashes=sources, dataset_file_sha256=data_hashes,
        attack_definitions=dict(SF="negate each Byzantine upload", IPM="-0.1 * honest-upload mean",
                                LF="original -honest-upload-mean message proxy; labels unchanged",
                                ALIE="honest mean + 1.335388348483105 * sample std (n=20,f=9)"),
    )


def verify_completed_run(result, run_root, expected_protocol_hash):
    if result.get("protocol_sha256") != expected_protocol_hash:
        raise ValueError("Existing run has another protocol")
    for relative, digest in result.get("artifact_sha256", {}).items():
        path = run_root / relative
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError("A completed run artifact is missing/changed: " + str(path))
    if not result.get("artifact_sha256"):
        raise ValueError("Completed run lacks artifact hashes")


def run_one(args, group, method, seed, train, test, partitions, calibration,
            honest_indices, out, protocol_hash, manifest, manifest_path):
    run_root = out / "runs" / group["id"] / method / ("seed_{}".format(seed))
    index_path = run_root / "result.json"
    if index_path.exists():
        previous = read_json(index_path)
        if previous.get("status") == "complete":
            verify_completed_run(previous, run_root, protocol_hash)
            print("Reused verified run {} {} seed={}".format(group["id"], method, seed), flush=True)
            return previous
    run_root.mkdir(parents=True, exist_ok=True)
    attempts = [int(p.name.split("_")[-1]) for p in run_root.glob("attempt_*")
                if p.is_dir() and p.name.split("_")[-1].isdigit()]
    attempt = run_root / ("attempt_{:03d}".format(max(attempts, default=0) + 1))
    attempt.mkdir(exist_ok=False)
    result = dict(status="running", group=group["id"], aggregator=group["aggregator"],
                  attack=group["attack"], method=method, seed=seed,
                  protocol_sha256=protocol_hash, attempt=attempt.name,
                  metrics_file=str((attempt / "metrics.csv").relative_to(run_root)),
                  target_file=str((attempt / "targets.json").relative_to(run_root)))
    atomic_json(index_path, result)
    atomic_json(attempt / "result.json", result)
    seed_everything(seed)
    device = torch.device(args.device)
    sync_device(device)
    started = time.perf_counter()
    algorithm_seconds = calibration_seconds = test_seconds = train_eval_seconds = 0.0
    engine = evaluated = None
    measured = args.record_comm_curve or bool(args.target_accuracies)
    try:
        loaders = make_client_loaders(train, partitions, args.batch_size, seed,
                                      num_workers=args.loader_workers)
        setup_tick = time.perf_counter()
        model = resnet20(num_classes=10).to(device=device, dtype=torch.float32)
        sync_device(device)
        setup_seconds = time.perf_counter() - setup_tick
        initial_hash = parameter_hash(model)
        previous_hash = manifest["initialization_sha256_by_seed"].get(str(seed))
        if previous_hash is not None and initial_hash != previous_hash:
            raise ValueError("Paired model initialization differs for seed " + str(seed))
        manifest["initialization_sha256_by_seed"][str(seed)] = initial_hash
        atomic_json(manifest_path, manifest)
        setup_tick = time.perf_counter()
        engine = BaselineEngine(model, loaders, method, group["aggregator"], group["attack"],
                                n_byzantine=args.n_byzantine,
                                gamma=(args.gamma if args.gamma is not None else METHOD_DEFAULT_GAMMA[method]), beta=args.beta,
                                l1_lambda=args.l1_lambda, compress_ratio=args.compress_ratio,
                                device=device, collect_message_metadata=measured,
                                diana_alpha=args.diana_alpha, prob_full=args.prob_full, seed=seed)
        sync_device(device)
        setup_seconds += time.perf_counter() - setup_tick
        messages0 = engine.initialize()
        sync_device(device)
        algorithm_seconds += setup_seconds + engine.initialization_update_seconds
        dimension = sum(p.numel() for p in model.parameters())
        result.update(initialization_sha256=initial_hash, parameter_count=dimension,
                      compression_k=max(1, int(dimension * args.compress_ratio)),
                      compressor=("randk" if method in METHODS[:3] else "topk"),
                      compression_alpha=(max(1, int(dimension * args.compress_ratio)) / dimension if method in METHODS[3:] else None),
                      compression_omega=(dimension / max(1, int(dimension * args.compress_ratio)) - 1 if method in METHODS[:3] else None),
                      gamma=(args.gamma if args.gamma is not None else METHOD_DEFAULT_GAMMA[method]),
                      regularization_update=REGULARIZATION_UPDATES[method],
                      engine_protocol=engine.protocol, communication_measured=measured)
        ledger = CommunicationLedger(args.n_clients, dimension, encoding=args.comm_encoding) if measured else None
        if ledger is not None:
            initialization = ledger.record_initialization(messages0, download_bits=args.n_clients * dimension * 32)
            atomic_json(attempt / "initialization_communication.json", initialization)
        targets = FirstObservedTargets(args.target_accuracies)
        calibration_loader = evaluation_loader(train, calibration, args.bn_calibration_batch_size,
                                               0, args.calibration_seed)
        train_loader = evaluation_loader(train, honest_indices, args.eval_batch_size,
                                         args.eval_workers, args.calibration_seed + 1)
        test_loader = evaluation_loader(test, None, args.eval_batch_size,
                                        args.eval_workers, args.calibration_seed + 2)
        with (attempt / "metrics.csv").open("x", newline="", encoding="utf-8") as metrics_file, \
             (attempt / "rounds.jsonl").open("x", encoding="utf-8") as rounds_file, \
             (attempt / "communication_clients.csv").open("x", newline="", encoding="utf-8") as comm_file:
            writer = csv.DictWriter(metrics_file, fieldnames=METRICS)
            writer.writeheader()
            comm_columns = ["round", "client_id", "nnz", "is_byzantine", "upload_payload_bits", "payload_encoding", "payload_kind"]
            comm_writer = csv.DictWriter(comm_file, fieldnames=comm_columns, extrasaction="ignore")
            comm_writer.writeheader()

            def evaluate(round_number):
                nonlocal calibration_seconds, test_seconds, train_eval_seconds, evaluated
                if evaluated is not None:
                    del evaluated
                    evaluated = None
                evaluated, duration = calibrate_bn_copy(engine.model, calibration_loader, device)
                calibration_seconds += duration
                sync_device(device)
                tick = time.perf_counter()
                test_metrics = evaluate_classifier(evaluated, test_loader, device)
                sync_device(device)
                test_seconds += time.perf_counter() - tick
                accuracy_observed_wall_seconds = time.perf_counter() - started
                tick = time.perf_counter()
                train_metrics = evaluate_classifier(evaluated, train_loader, device)
                vector = engine.parameters_vector()
                l1_norm = float(vector.detach().double().abs().sum().item())
                zero_fraction = float((vector == 0).float().mean().item())
                sync_device(device)
                train_eval_seconds += time.perf_counter() - tick
                row = dict(round=round_number, train_ce=train_metrics["ce"],
                           l1_norm=l1_norm, l1_penalty=args.l1_lambda * l1_norm,
                           train_objective=train_metrics["ce"] + args.l1_lambda * l1_norm,
                           test_accuracy=test_metrics["accuracy"], test_ce=test_metrics["ce"],
                           train_eval_samples=train_metrics["n"], test_eval_samples=test_metrics["n"],
                           exact_zero_fraction=zero_fraction,
                           wall_seconds=time.perf_counter() - started,
                           accuracy_observed_wall_seconds=accuracy_observed_wall_seconds,
                           algorithm_seconds=algorithm_seconds,
                           bn_calibration_seconds=calibration_seconds, test_seconds=test_seconds,
                           train_evaluation_seconds=train_eval_seconds)
                snapshot = ledger.snapshot() if ledger is not None else {}
                for name in METRICS:
                    if name.startswith("communication_"):
                        row[name] = snapshot.get(name)
                if any(isinstance(value, float) and not math.isfinite(value)
                       for value in row.values()):
                    raise FloatingPointError("Nonfinite evaluation metric")
                writer.writerow(row)
                metrics_file.flush()
                targets.observe(row)
                atomic_json(attempt / "targets.json", targets.records())
                print("{} {} seed={} round={}/{} J={:.6f} acc={:.4f} B_T={} bit/client".format(
                    group["id"], method, seed, round_number, args.rounds,
                    row["train_objective"], row["test_accuracy"], row["communication_B_T_bits"]), flush=True)
                return row

            final_row = evaluate(0)
            for t in range(1, args.rounds + 1):
                step = engine.step(t)
                algorithm_seconds += step["update_seconds"]
                if ledger is not None:
                    snapshot = ledger.record_round(t, step["messages"])
                    for message in ledger.last_messages:
                        comm_writer.writerow(dict(round=t, **message))
                    comm_file.flush()
                else:
                    snapshot = {}
                rounds_file.write(json.dumps(dict(round=t, batch_ce=step["batch_loss"],
                                                  update_seconds=step["update_seconds"],
                                                  gradient_evaluations_per_client=step["gradient_evaluations_per_client"],
                                                  method_diagnostics={name: step[name] for name in (
                                                      "gradient_batch_forwards_by_client", "gradient_examples_by_client",
                                                      "marina_full_refresh_by_client", "marina_full_refresh_clients")
                                                      if name in step},
                                                  **snapshot), allow_nan=False) + "\n")
                rounds_file.flush()
                if t % args.eval_every == 0 or t == args.rounds:
                    final_row = evaluate(t)
            metadata = dict(model="resnet20", classes=10, round=args.rounds,
                            method=method, aggregator=group["aggregator"], attack=group["attack"],
                            seed=seed, protocol_sha256=protocol_hash, bn_policy=BN_POLICY,
                            initialization_sha256=initial_hash)
            save_checkpoint(attempt / "final_training_model.pt", engine.model,
                            dict(metadata, state_kind="optimization parameters and restored training BN buffers"))
            save_checkpoint(attempt / "final_evaluation_model.pt", evaluated,
                            dict(metadata, state_kind="same final parameters with calibrated inference BN buffers"))
        result.update(status="complete", final_metrics=final_row, targets=targets.records(),
                      parameter_sha256=parameter_hash(engine.model),
                      run_wall_seconds_including_final_save=time.perf_counter() - started,
                      artifact_sha256={str(p.relative_to(run_root)): file_hash(p)
                                       for p in attempt.iterdir()
                                       if p.is_file() and p.name != "result.json"})
        atomic_json(attempt / "result.json", result)
        atomic_json(index_path, result)
        return result
    except BaseException as error:
        result.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter() - started)
        atomic_json(attempt / "result.json", result)
        atomic_json(index_path, result)
        raise
    finally:
        del evaluated, engine
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "cifar10_resnet20_baselines")
    parser.add_argument("--data-root", type=Path, default=HERE / "data" / "CIFAR10")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=None, help="Optional override for all methods; default original main: 0.005 for first three, 0.01 for EF21 methods")
    parser.add_argument("--diana-alpha", type=float, default=0.01)
    parser.add_argument("--prob-full", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--l1-lambda", type=float, default=1e-4)
    parser.add_argument("--compress-ratio", type=float, default=0.1)
    parser.add_argument("--n-clients", type=int, default=20)
    parser.add_argument("--n-byzantine", type=int, default=9)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--partition-seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=50000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--train-eval-limit", type=int, default=0,
                        help="0 evaluates the full honest-training union; positive takes a common fixed subset")
    parser.add_argument("--bn-calibration-size", type=int, default=1024)
    parser.add_argument("--bn-calibration-batch-size", type=int, default=128)
    parser.add_argument("--calibration-seed", type=int, default=424242)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--loader-workers", type=int, default=0, help="DataLoader workers PER CLIENT")
    parser.add_argument("--eval-workers", type=int, default=0)
    parser.add_argument("--aggregators", choices=AGGREGATORS, nargs="+", default=AGGREGATORS)
    parser.add_argument("--attacks", choices=ATTACKS, nargs="+", default=ATTACKS)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    curve = parser.add_mutually_exclusive_group()
    curve.add_argument("--record-comm-curve", dest="record_comm_curve", action="store_true")
    curve.add_argument("--no-record-comm-curve", dest="record_comm_curve", action="store_false")
    parser.set_defaults(record_comm_curve=True)
    parser.add_argument("--comm-encoding", choices=["adaptive", "sparse", "dense"], default="adaptive")
    parser.add_argument("--target-accuracies", type=float, nargs="*", default=[])
    args = parser.parse_args(argv)
    for name in ("rounds", "batch_size", "n_clients", "eval_every", "eval_batch_size",
                 "train_limit", "test_limit", "bn_calibration_size", "bn_calibration_batch_size", "threads"):
        if getattr(args, name) <= 0:
            parser.error(name + " must be positive")
    if not 0 <= args.n_byzantine < args.n_clients / 2:
        parser.error("Require 0 <= n_byzantine < n_clients/2")
    if args.n_clients != 20 or args.n_byzantine != 9:
        parser.error("This fixed eight-group protocol uses n=20,f=9 (including the preserved ALIE constant)")
    for names in (args.seeds, args.aggregators, args.attacks, args.methods):
        if len(set(names)) != len(names):
            parser.error("Seeds and selections must be distinct")
    if len(args.seeds) != 3:
        parser.error("Exactly three paired random seeds are required")
    if any(seed < 0 or seed >= 2 ** 32 - args.n_clients for seed in args.seeds):
        parser.error("Seeds must fit NumPy/Torch paired initialization")
    if args.partition_seed < 0 or args.calibration_seed < 0:
        parser.error("Partition/calibration seeds must be nonnegative")
    if args.loader_workers < 0 or args.eval_workers < 0 or args.train_eval_limit < 0:
        parser.error("Worker counts and train_eval_limit cannot be negative")
    if ((args.gamma is not None and (not math.isfinite(args.gamma) or args.gamma <= 0))
            or not math.isfinite(args.diana_alpha) or not 0 < args.diana_alpha <= 1
            or not math.isfinite(args.prob_full) or not 0 <= args.prob_full <= 1
            or not math.isfinite(args.l1_lambda) or args.l1_lambda <= 0
            or not 0 < args.beta <= 1 or not 0 < args.compress_ratio <= 1):
        parser.error("Invalid shared optimization parameters")
    if any(not math.isfinite(t) or not 0 <= t <= 1 for t in args.target_accuracies):
        parser.error("Targets must be accuracy fractions in [0,1]")
    if len(set(args.target_accuracies)) != len(args.target_accuracies):
        parser.error("Targets must be distinct")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install matching GPU PyTorch on the server.")
    args.out = args.out.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    startup_state = validate_output_directory(args.out)
    if startup_state == "partition_prepared":
        print("Found prepared partition without manifest; validating its SHA, indices and pairing before reuse.", flush=True)
    # Exclusive lock prevents two local/server invocations from mixing outputs.
    lock = args.out / ".run.lock"
    try:
        descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise FileExistsError("Another process acquired the output lock: " + str(lock)) from error
    os.write(descriptor, (str(os.getpid()) + "\n").encode("ascii"))
    os.close(descriptor)
    def on_termination(signum, frame):
        raise KeyboardInterrupt("Received termination signal " + str(signum))
    previous_sigterm = signal.signal(signal.SIGTERM, on_termination)
    manifest_path = args.out / "manifest.json"
    manifest = None
    try:
        started = time.perf_counter()
        train, test = load_cifar10(args.data_root, args.train_limit, args.test_limit, args.download)
        partitions, calibration, honest, partition_meta = paired_partition(args.out, args, len(train))
        sources = source_hashes()
        common = protocol(args, len(train), len(test), sources, cifar10_file_hashes(args.data_root))
        common["actual_calibration_size"] = len(calibration)
        common["actual_train_eval_size"] = len(honest)
        common["partition_arrays_sha256"] = partition_meta["partition_arrays_sha256"]
        digest = hashlib.sha256(json.dumps(common, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
        groups = [dict(id=(agg + "_" + attack).lower(), aggregator=agg, attack=attack)
                  for agg in args.aggregators for attack in args.attacks]
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest.get("protocol_sha256") != digest:
                raise ValueError("Existing output has different settings/data/source. Choose a NEW --out directory.")
            manifest["status"] = "running"
        else:
            manifest = dict(schema="cifar10_resnet20_baselines_v1", status="running",
                            protocol=common, protocol_sha256=digest, groups=groups,
                            methods=args.methods, seeds=args.seeds,
                            record_comm_curve=args.record_comm_curve,
                            initialization_sha256_by_seed={}, completed_runs=0,
                            expected_runs=len(groups) * len(args.methods) * len(args.seeds),
                            dataset_preparation_seconds=time.perf_counter() - started,
                            runtime=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                         cuda=torch.version.cuda, device=args.device))
        atomic_json(manifest_path, manifest)
        completed = 0
        # Rotate execution order by seed to avoid always putting one method first.
        for group in groups:
            for seed_index, seed in enumerate(args.seeds):
                order = args.methods[seed_index % len(args.methods):] + args.methods[:seed_index % len(args.methods)]
                for method in order:
                    run_one(args, group, method, seed, train, test, partitions,
                            calibration, honest, args.out, digest, manifest, manifest_path)
                    completed += 1
                    manifest["completed_runs"] = completed
                    atomic_json(manifest_path, manifest)
        if source_hashes() != sources:
            raise ValueError("Source files changed during the experiment")
        manifest.update(status="complete", completed_runs=completed)
        atomic_json(manifest_path, manifest)
        print("Completed {} runs. Manifest: {}".format(completed, manifest_path), flush=True)
    except BaseException as error:
        # Never mark an incompatible pre-existing experiment as failed.
        if manifest is not None and manifest.get("protocol_sha256") == locals().get("digest"):
            manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            last_error=str(error))
            atomic_json(manifest_path, manifest)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if lock.exists():
            lock.unlink()


if __name__ == "__main__":
    main()

"""Offline, fixed-design MNIST sensitivity experiments; execute on the server.

The new training/plotting entry points were not executed at delivery time.
The approved design has 12 unique configurations and three paired seeds.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from communication import CommunicationLedger, FirstObservedTargets
from core import AblationEngine
from data import (PARTITION_POLICIES, load_mnist, make_partition, make_client_loaders,
                  mnist_file_hashes, partition_arrays_sha256, save_partition)
from model_cnn import cnn
from plan import SEEDS, build_plan
from runtime import sync_device


HERE = Path(__file__).resolve().parent
SCHEMA = "mnist_sensitivity_v1"
METRICS = ["round", "train_objective", "train_ce", "l1_norm", "l1_penalty",
           "test_accuracy", "test_ce", "train_eval_samples", "test_eval_samples",
           "exact_zero_fraction", "wall_seconds", "accuracy_observed_wall_seconds",
           "algorithm_seconds", "test_seconds", "train_evaluation_seconds",
           "bn_calibration_seconds", "gradient_samples_per_client_cumulative",
           "gradient_samples_total_cumulative", "communication_B_T_bits",
           "communication_cumulative_total_bits", "communication_cumulative_honest_bits",
           "communication_cumulative_byzantine_bits"]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    files = list(HERE.glob("*.py"))
    files += [HERE / "reference_partition.json", HERE / "DATA_MANIFEST.json"]
    return {p.name: file_hash(p) for p in sorted(files)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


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


def validate_output_directory(out):
    entries = list(out.iterdir())
    lock = out / ".run.lock"
    if lock.exists():
        raise FileExistsError("Output lock exists: {}. Confirm the original process has stopped before manually removing it, or choose a NEW OUT.".format(lock))
    path = out / "manifest.json"
    if path.exists():
        saved = read_json(path)
        if saved.get("schema") != SCHEMA or not isinstance(saved.get("protocol_sha256"), str):
            raise FileExistsError("Unrecognized experiment; preserve it and choose a NEW OUT: " + str(out))
    elif entries:
        raise FileExistsError("Nonempty output without a compatible manifest; no files removed. Choose a NEW OUT: " + str(out))


def persist_partition(out, key, spec, parts, labels, partition_seed, dataset_size):
    path = out / "partitions" / (key + ".npz")
    metadata_path = path.with_suffix(".meta.json")
    expected = partition_arrays_sha256(parts)
    if path.exists() or metadata_path.exists():
        if not path.is_file() or not metadata_path.is_file():
            raise FileExistsError("Incomplete partition pair preserved; choose a NEW OUT: " + str(path))
        metadata = read_json(metadata_path)
        if (metadata["npz_sha256"] != file_hash(path)
                or metadata["partition_arrays_sha256"] != expected
                or metadata["kind"] != spec["kind"]
                or metadata.get("alpha") != spec["alpha"]):
            raise ValueError("Saved partition differs: " + str(path))
        with np.load(path, allow_pickle=False) as saved:
            if (int(saved["partition_seed"]) != partition_seed
                    or int(saved["dataset_size"]) != dataset_size
                    or any(not np.array_equal(saved["client_{:03d}".format(i)], part)
                           for i, part in enumerate(parts))):
                raise ValueError("Saved partition indices changed: " + str(path))
    else:
        metadata = save_partition(path, parts, partition_seed, dataset_size,
                                  labels=labels, kind=spec["kind"], alpha=spec["alpha"])
    return dict(file=path.relative_to(out).as_posix(),
                metadata_file=metadata_path.relative_to(out).as_posix(),
                partition_arrays_sha256=expected, metadata=metadata)


def evaluation_loader(dataset, batch_size, workers, seed):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=workers, generator=torch.Generator().manual_seed(seed))


def evaluate_classifier(model, loader, device):
    # The original MNIST CNN has no BatchNorm or dropout. Restore mode anyway.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    try:
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device, dtype=torch.long)
                logits = model(inputs)
                total_loss += float(F.cross_entropy(logits, labels, reduction="sum").item())
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                count += int(labels.numel())
    finally:
        for module, mode in modes:
            module.training = mode
    if count == 0:
        raise ValueError("An evaluation dataset is empty")
    return dict(ce=total_loss / count, accuracy=correct / count, n=count)


def verify_completed(result, root, protocol_hash, partition_hash):
    if (result.get("protocol_sha256") != protocol_hash
            or result.get("partition_sha256") != partition_hash
            or not result.get("artifact_sha256")):
        raise ValueError("Completed run has another protocol/partition or lacks proofs")
    for name, expected in result["artifact_sha256"].items():
        path = (root / name).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError:
            raise ValueError("Run artifact escapes its seed directory")
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError("Completed artifact missing or changed: " + str(path))


def run_one(args, config, seed, train, test, parts, partition_hash,
            out, protocol_hash, manifest):
    identifier, settings = config["id"], config["settings"]
    root = out / "runs" / identifier / ("seed_{}".format(seed))
    index_path = root / "result.json"
    if index_path.exists():
        previous = read_json(index_path)
        if previous.get("status") == "complete":
            verify_completed(previous, root, protocol_hash, partition_hash)
            print("Reused verified run {} seed={}".format(identifier, seed), flush=True)
            return previous
    root.mkdir(parents=True, exist_ok=True)
    attempts = [int(p.name.split("_")[-1]) for p in root.glob("attempt_*")
                if p.is_dir() and p.name.split("_")[-1].isdigit()]
    attempt = root / ("attempt_{:03d}".format(max(attempts, default=0) + 1))
    attempt.mkdir(exist_ok=False)
    result = dict(status="running", config_id=identifier, seed=seed, settings=settings,
                  partition_sha256=partition_hash, protocol_sha256=protocol_hash,
                  attempt=attempt.name,
                  metrics_file=(attempt / "metrics.csv").relative_to(root).as_posix(),
                  target_file=(attempt / "targets.json").relative_to(root).as_posix())
    atomic_json(index_path, result)
    atomic_json(attempt / "result.json", result)
    seed_everything(seed)
    device = torch.device(args.device)
    sync_device(device)
    started = time.perf_counter()
    algorithm_seconds = test_seconds = train_eval_seconds = 0.0
    engine = None
    measured = args.record_comm_curve or bool(args.target_accuracies)
    try:
        tick = time.perf_counter()
        model = cnn(num_classes=10).to(device=device, dtype=torch.float32)
        sync_device(device)
        setup_seconds = time.perf_counter() - tick
        initial_hash = parameter_hash(model)
        known = manifest["initialization_sha256_by_seed"].get(str(seed))
        if known is not None and initial_hash != known:
            raise ValueError("Paired model initialization differs for seed " + str(seed))
        manifest["initialization_sha256_by_seed"][str(seed)] = initial_hash
        atomic_json(out / "manifest.json", manifest)
        loaders = make_client_loaders(train, parts, settings["batch_size"], seed,
                                      num_workers=args.loader_workers)
        tick = time.perf_counter()
        engine = AblationEngine(model, loaders, "full", "RFA", "IPM",
                                n_byzantine=settings["n_byzantine"], gamma=settings["gamma"],
                                beta=settings["beta"], l1_lambda=settings["l1_lambda"],
                                compress_ratio=settings["compress_ratio"], device=device,
                                collect_message_metadata=measured)
        sync_device(device)
        setup_seconds += time.perf_counter() - tick
        messages0 = engine.initialize()
        algorithm_seconds += setup_seconds + engine.initialization_update_seconds
        dimension = engine.parameters_vector().numel()
        if dimension != 268362:
            raise ValueError("The original one-channel MNIST CNN parameter count changed")
        result.update(initialization_sha256=initial_hash, parameter_count=dimension,
                      compression_k=engine.k, compression_alpha=engine.k / dimension,
                      engine_protocol=engine.protocol, communication_measured=measured)
        ledger = CommunicationLedger(20, dimension, encoding=args.comm_encoding) if measured else None
        if ledger is not None:
            initialization = ledger.record_initialization(messages0, download_bits=20 * dimension * 32)
            atomic_json(attempt / "initialization_communication.json", initialization)
        targets = FirstObservedTargets(args.target_accuracies)
        test_loader = evaluation_loader(test, args.eval_batch_size, args.eval_workers, seed + 100000)
        train_loader = evaluation_loader(train, args.eval_batch_size, args.eval_workers, seed + 200000)
        with (attempt / "metrics.csv").open("x", newline="", encoding="utf-8") as metric_file, \
             (attempt / "rounds.jsonl").open("x", encoding="utf-8") as round_file, \
             (attempt / "communication_clients.csv").open("x", newline="", encoding="utf-8") as comm_file:
            metric_writer = csv.DictWriter(metric_file, fieldnames=METRICS)
            metric_writer.writeheader()
            fields = ["round", "client_id", "nnz", "is_byzantine", "upload_payload_bits",
                      "payload_encoding", "payload_kind"]
            comm_writer = csv.DictWriter(comm_file, fieldnames=fields, extrasaction="ignore")
            comm_writer.writeheader()

            def evaluate(round_number):
                nonlocal test_seconds, train_eval_seconds
                sync_device(device)
                tick = time.perf_counter()
                testing = evaluate_classifier(engine.model, test_loader, device)
                sync_device(device)
                test_seconds += time.perf_counter() - tick
                observed_time = time.perf_counter() - started
                tick = time.perf_counter()
                training = evaluate_classifier(engine.model, train_loader, device)
                vector = engine.parameters_vector()
                l1 = float(vector.detach().double().abs().sum().item())
                zeros = float((vector == 0).double().mean().item())
                sync_device(device)
                train_eval_seconds += time.perf_counter() - tick
                samples = settings["batch_size"] * (1 + 2 * round_number)
                row = dict(round=round_number, train_ce=training["ce"], l1_norm=l1,
                           l1_penalty=settings["l1_lambda"] * l1,
                           train_objective=training["ce"] + settings["l1_lambda"] * l1,
                           test_accuracy=testing["accuracy"], test_ce=testing["ce"],
                           train_eval_samples=training["n"], test_eval_samples=testing["n"],
                           exact_zero_fraction=zeros, wall_seconds=time.perf_counter() - started,
                           accuracy_observed_wall_seconds=observed_time,
                           algorithm_seconds=algorithm_seconds, test_seconds=test_seconds,
                           train_evaluation_seconds=train_eval_seconds, bn_calibration_seconds=0.0,
                           gradient_samples_per_client_cumulative=samples,
                           gradient_samples_total_cumulative=20 * samples)
                snapshot = ledger.snapshot() if ledger is not None else {}
                for name in METRICS:
                    if name.startswith("communication_"):
                        row[name] = snapshot.get(name)
                if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                    raise FloatingPointError("Non-finite evaluation observation")
                metric_writer.writerow(row)
                metric_file.flush()
                targets.observe(row)
                atomic_json(attempt / "targets.json", targets.records())
                print("{} seed={} round={}/{} J={:.6f} acc={:.4f} B_T={} bit/client".format(
                    identifier, seed, round_number, args.rounds, row["train_objective"],
                    row["test_accuracy"], row["communication_B_T_bits"]), flush=True)
                return row

            final = evaluate(0)
            for t in range(1, args.rounds + 1):
                step = engine.step(t)
                algorithm_seconds += step["update_seconds"]
                snapshot = ledger.record_round(t, step["messages"]) if ledger is not None else {}
                if ledger is not None:
                    for message in ledger.last_messages:
                        comm_writer.writerow(dict(round=t, **message))
                    comm_file.flush()
                round_file.write(json.dumps(dict(round=t, batch_ce=step["batch_loss"],
                    update_seconds=step["update_seconds"], gradient_evaluations_per_client=2,
                    gradient_samples_per_client_cumulative=settings["batch_size"] * (1 + 2 * t),
                    **snapshot), allow_nan=False) + "\n")
                round_file.flush()
                if t % args.eval_every == 0 or t == args.rounds:
                    final = evaluate(t)
            state = {name: value.detach().cpu().clone() for name, value in engine.model.state_dict().items()}
            with (attempt / "final_model.pt").open("xb") as checkpoint:
                torch.save(dict(state_dict=state, metadata=dict(config_id=identifier, seed=seed,
                    settings=settings, round=args.rounds, state_kind="final x_T", model="mnist_cnn",
                    protocol_sha256=protocol_hash, partition_sha256=partition_hash)), checkpoint)
        result.update(status="complete", final_metrics=final, targets=targets.records(),
                      parameter_sha256=parameter_hash(engine.model),
                      run_wall_seconds_including_final_save=time.perf_counter() - started,
                      artifact_sha256={p.relative_to(root).as_posix(): file_hash(p)
                          for p in attempt.iterdir() if p.is_file() and p.name != "result.json"})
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
        del engine
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "mnist_sensitivity")
    parser.add_argument("--data-root", type=Path, default=HERE / "data" / "MNIST")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--eval-workers", type=int, default=0)
    parser.add_argument("--comm-encoding", choices=["adaptive", "sparse", "dense"], default="adaptive")
    curve = parser.add_mutually_exclusive_group()
    curve.add_argument("--record-comm-curve", dest="record_comm_curve", action="store_true")
    curve.add_argument("--no-record-comm-curve", dest="record_comm_curve", action="store_false")
    parser.set_defaults(record_comm_curve=True)
    parser.add_argument("--target-accuracies", type=float, nargs="*", default=[])
    args = parser.parse_args(argv)
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Exactly three distinct paired seeds are required")
    if any(seed < 0 or seed >= 2**32 - 200000 for seed in args.seeds):
        parser.error("Seed is outside the paired NumPy/Torch generator range")
    if any(getattr(args, name) <= 0 for name in ["rounds", "eval_every", "eval_batch_size", "threads"]):
        parser.error("Rounds, evaluation intervals, batch size and threads must be positive")
    if args.loader_workers < 0 or args.eval_workers < 0:
        parser.error("Worker counts cannot be negative")
    if (len(set(args.target_accuracies)) != len(args.target_accuracies)
            or any(not math.isfinite(t) or not 0 <= t <= 1 for t in args.target_accuracies)):
        parser.error("Targets must be distinct accuracy fractions in [0,1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; install matching GPU PyTorch on the server")
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    validate_output_directory(out)
    lock = out / ".run.lock"
    descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, (str(os.getpid()) + "\n").encode("ascii"))
    os.close(descriptor)

    def terminate(signum, frame):
        raise KeyboardInterrupt("Received termination signal " + str(signum))

    old_signal = signal.signal(signal.SIGTERM, terminate)
    manifest = None
    digest = None
    try:
        tick = time.perf_counter()
        data_root = args.data_root.expanduser().resolve()
        train, test = load_mnist(data_root, train_limit=10000, test_limit=1000, download=False)
        configurations, studies = build_plan()
        parts_by_key, partition_specs = {}, {}
        for config in configurations:
            s = config["settings"]
            key = s["partition_key"]
            if key not in parts_by_key:
                parts_by_key[key] = make_partition(len(train), 20, 42, s["partition_kind"],
                                                   alpha=s["dirichlet_alpha"], labels=train.targets)
                partition_specs[key] = dict(kind=s["partition_kind"], alpha=s["dirichlet_alpha"])
        hashes = {key: partition_arrays_sha256(parts) for key, parts in parts_by_key.items()}
        sources = source_hashes()
        common = dict(dataset="MNIST", model="original CNN: 16/32 conv, 2048->128->10, 268362 parameters",
            full_bundled_dataset=dict(train=60000, test=10000), train_size=len(train), test_size=len(test),
            preprocessing="PIL bilinear Resize32x32 then FP32 ToTensor /255, cached; no augmentation or normalization",
            algorithm="full Byz-EF21-MPROX: STORM + EF21 + unscaled Top-k + RFA + L1 prox",
            aggregator="RFA", attack="IPM", ipm_strength=0.1,
            attack_scope="post-compression uploaded increments; first f client IDs; none for f=0",
            n_clients=20, partition_seed=42, partition_policies=PARTITION_POLICIES,
            partition_sha256_by_key=hashes, configurations=configurations, studies=studies,
            seeds=args.seeds, rounds=args.rounds, eval_every=args.eval_every,
            evaluation_rounds=list(range(0, args.rounds + 1, args.eval_every)) +
                              ([] if args.rounds % args.eval_every == 0 else [args.rounds]),
            train_objective="fixed full selected 10000-image training pool CE + configured lambda*L1(all parameters)",
            evaluation_note="the fixed global-pool CE is common across f and partitions; old honest-client duplicate-union CE logging is not reused; updates unchanged",
            regularization_comparison="different lambda values define different objectives; compare test accuracy and sparsity, not raw objective rankings",
            gradient_sample_counter="batch_size*(1+2*t) per client including initialization; no evaluation forward samples included",
            bn_policy="original CNN contains no BatchNorm", checkpoint_policy="final x_T; original post-training random output selection not invoked",
            tuning_budget=0, dtype="float32", deterministic=True, device=args.device,
            threads=args.threads, loader_workers=args.loader_workers, eval_workers=args.eval_workers,
            eval_batch_size=args.eval_batch_size, record_comm_curve=args.record_comm_curve,
            communication_formula="B_T = sum_{t=1}^T sum_{i in A_t} b_ti / n",
            communication_units="bits per total client; plots Mbit/client = B_T/1e6",
            communication_encoding=args.comm_encoding,
            communication_encoding_formula="adaptive=min(64*nnz,32*d), value32+index32; actual post-attack messages",
            initialization_in_B_T=False, downlink_in_B_T=False, target_accuracies=args.target_accuracies,
            target_rule="first observed threshold crossing; no interpolation and no early stopping",
            source_hashes=sources, dataset_file_sha256=mnist_file_hashes(data_root))
        digest = hashlib.sha256(json.dumps(common, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
        manifest_path = out / "manifest.json"
        if manifest_path.exists():
            saved = read_json(manifest_path)
            if saved.get("protocol_sha256") != digest:
                raise ValueError("Settings, source or data differ; preserve this experiment and choose a NEW OUT")
            manifest = saved
            manifest["status"] = "preparing"
        else:
            manifest = dict(schema=SCHEMA, status="preparing", protocol=common, protocol_sha256=digest,
                            configurations=configurations, studies=studies, seeds=args.seeds,
                            record_comm_curve=args.record_comm_curve, completed_runs=0, expected_runs=36,
                            initialization_sha256_by_seed={}, partitions={},
                            runtime=dict(python=sys.version, platform=platform.platform(),
                                         torch=torch.__version__, cuda=torch.version.cuda, device=args.device))
        # Save a recognized manifest before partition files so interrupted setup
        # cannot leave an unrecognized nonempty output directory.
        atomic_json(manifest_path, manifest)
        for key, parts in parts_by_key.items():
            manifest["partitions"][key] = persist_partition(out, key, partition_specs[key], parts,
                                                           train.targets, 42, len(train))
        manifest.update(status="running", dataset_preparation_seconds=time.perf_counter() - tick)
        atomic_json(manifest_path, manifest)
        completed = 0
        for seed_index, seed in enumerate(args.seeds):
            order = configurations[seed_index:] + configurations[:seed_index]
            for config in order:
                key = config["settings"]["partition_key"]
                run_one(args, config, seed, train, test, parts_by_key[key], hashes[key],
                        out, digest, manifest)
                completed += 1
                manifest["completed_runs"] = completed
                atomic_json(manifest_path, manifest)
        if source_hashes() != sources:
            raise ValueError("Source files changed while training")
        manifest.update(status="complete", completed_runs=completed)
        atomic_json(manifest_path, manifest)
        print("Completed {} runs. Manifest: {}".format(completed, manifest_path), flush=True)
    except BaseException as error:
        if manifest is not None and manifest.get("protocol_sha256") == digest:
            manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            last_error=str(error))
            atomic_json(out / "manifest.json", manifest)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_signal)
        if lock.exists() and lock.read_text(encoding="ascii").strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    main()

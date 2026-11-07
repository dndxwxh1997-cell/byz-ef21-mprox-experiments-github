"""Fresh, paired MNIST CNN ablations without historical result dependencies."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from core import AblationEngine, VARIANTS, AGGREGATORS, ATTACKS
from data import (load_mnist, make_client_loaders, make_partition,
                  mnist_file_hashes, partition_arrays_sha256)
from model_cnn import cnn
from runtime import sync_device


HERE = Path(__file__).resolve().parent
SCHEMA = "portable_mnist_ablation_v1"
SETTINGS = dict(n_clients=20, n_byzantine=9, batch_size=10, gamma=0.01,
                beta=0.1, l1_lambda=1e-4, compress_ratio=0.1)
METRIC_FIELDS = (
    "round", "train_objective", "train_ce", "l1_norm", "l1_penalty",
    "test_accuracy", "test_ce", "exact_zero_fraction",
    "accuracy_observed_wall_seconds", "wall_seconds", "algorithm_seconds",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class WeightedHonestDataset(Dataset):
    """Each training-pool example appears once with its honest-client weight."""

    def __init__(self, train, partitions, byzantine_count):
        weights = np.zeros(len(train), dtype=np.float64)
        honest = partitions[byzantine_count:]
        if not honest or any(len(indices) == 0 for indices in honest):
            raise ValueError("At least one nonempty honest client is required")
        for indices in honest:
            np.add.at(weights, indices, 1.0 / (len(honest) * len(indices)))
        self.indices = np.flatnonzero(weights)
        self.weights = torch.as_tensor(weights[self.indices], dtype=torch.float64)
        self.train = train
        if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12):
            raise ValueError("Honest local objective weights must sum to one")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.train[int(self.indices[index])]
        return image, label, self.weights[index]


def evaluation_loader(dataset, seed, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def evaluate(model, objective_loader, test_loader, device, lam):
    was_training = model.training
    model.eval()
    try:
        correct, count, test_loss = 0, 0, 0.0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            test_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += labels.numel()
        sync_device(device)
        test_finished = time.perf_counter()
        ce = torch.zeros((), device=device, dtype=torch.float64)
        for images, labels, weights in objective_loader:
            images, labels, weights = images.to(device), labels.to(device), weights.to(device)
            losses = F.cross_entropy(model(images), labels, reduction="none")
            ce += (losses.to(torch.float64) * weights).sum()
        l1 = sum(parameter.detach().abs().sum(dtype=torch.float64)
                 for parameter in model.parameters()).item()
        zero = sum(int(torch.count_nonzero(parameter == 0).item()) for parameter in model.parameters())
        size = sum(parameter.numel() for parameter in model.parameters())
        if count == 0 or size == 0:
            raise ValueError("Empty test data or parameter vector")
        result = dict(train_ce=ce.item(), l1_norm=l1, l1_penalty=lam * l1,
                      train_objective=ce.item() + lam * l1,
                      test_accuracy=correct / count, test_ce=test_loss / count,
                      exact_zero_fraction=zero / size)
        if any(not math.isfinite(value) for value in result.values()):
            raise FloatingPointError("Non-finite evaluation")
        return result, test_finished
    finally:
        model.train(was_training)


@contextmanager
def output_lock(out):
    import fcntl

    with (out / ".run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns the output directory") from error
        yield


def run_one(args, aggregator, attack, variant, seed, train, test, partitions,
            manifest, manifest_path):
    run_root = args.out / "runs" / aggregator / attack / variant / ("seed_" + str(seed))
    run_root.mkdir(parents=True, exist_ok=True)
    attempts = [int(path.name[8:]) for path in run_root.glob("attempt_*")
                if path.is_dir() and path.name[8:].isdigit()]
    attempt = run_root / ("attempt_{:03d}".format(max(attempts, default=0) + 1))
    attempt.mkdir()
    seed_everything(seed)
    model = cnn().to(args.device)
    initial_hash = parameter_hash(model)
    known = manifest["initialization_sha256_by_seed"].get(str(seed))
    if known is not None and known != initial_hash:
        raise ValueError("Paired initialization changed")
    manifest["initialization_sha256_by_seed"][str(seed)] = initial_hash
    write_json(manifest_path, manifest)
    loaders = make_client_loaders(train, partitions, SETTINGS["batch_size"], seed)
    objective = WeightedHonestDataset(train, partitions, SETTINGS["n_byzantine"])
    objective_loader = evaluation_loader(objective, seed + 200000, args.eval_batch_size)
    test_loader = evaluation_loader(test, seed + 100000, args.eval_batch_size)
    sync_device(args.device)
    started = time.perf_counter()
    engine = AblationEngine(model, loaders, variant, aggregator, attack,
                            n_byzantine=SETTINGS["n_byzantine"], gamma=SETTINGS["gamma"],
                            beta=SETTINGS["beta"], l1_lambda=SETTINGS["l1_lambda"],
                            compress_ratio=SETTINGS["compress_ratio"], device=args.device,
                            collect_message_metadata=False)
    engine.initialize()
    algorithm_seconds = engine.initialization_update_seconds
    rows, first_invalid = [], None
    metrics_path = attempt / "metrics.csv"
    with metrics_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for step in range(args.rounds + 1):
            try:
                if step:
                    update = engine.step(step)
                    algorithm_seconds += update["update_seconds"]
                if step % args.eval_every == 0 or step == args.rounds:
                    values, test_finished = evaluate(engine.model, objective_loader,
                                                     test_loader, args.device, SETTINGS["l1_lambda"])
                    sync_device(args.device)
                    row = dict(round=step, **values, algorithm_seconds=algorithm_seconds,
                               accuracy_observed_wall_seconds=test_finished - started,
                               wall_seconds=time.perf_counter() - started)
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    print("{} {} {} seed={} round={} objective={:.6f} accuracy={:.4f}".format(
                        aggregator, attack, variant, seed, step, row["train_objective"],
                        row["test_accuracy"]), flush=True)
            except FloatingPointError as error:
                first_invalid = step
                failure = str(error)
                break
    result = dict(aggregator=aggregator, attack=attack, variant=variant, seed=seed,
                  initialization_sha256=initial_hash,
                  metrics=metrics_path.relative_to(args.out).as_posix(),
                  status="completed" if first_invalid is None else "diverged",
                  observed_rounds=[row["round"] for row in rows])
    if first_invalid is None:
        checkpoint = attempt / "final_model.pt"
        torch.save(dict(state_dict={name: value.detach().cpu().clone()
                                    for name, value in engine.model.state_dict().items()},
                        metadata=dict(round=args.rounds, state_kind="final x_T", seed=seed,
                                      variant=variant, aggregator=aggregator, attack=attack,
                                      settings=SETTINGS, final_metrics=rows[-1])), checkpoint)
        result["final_model"] = checkpoint.relative_to(args.out).as_posix()
        result["final_model_sha256"] = file_hash(checkpoint)
        result["final_metrics"] = rows[-1]
    else:
        result.update(first_invalid_round=first_invalid, divergence_reason=failure,
                      last_valid_eval_round=rows[-1]["round"] if rows else None)
    result["metrics_sha256"] = file_hash(metrics_path)
    write_json(attempt / "result.json", result)
    del engine
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run(args):
    data_hashes = mnist_file_hashes(args.data_root)
    sources = {path.name: file_hash(path) for path in sorted(HERE.glob("*.py"))}
    sources["reference_partition.json"] = file_hash(HERE / "reference_partition.json")
    protocol = dict(dataset="MNIST", model="original one-channel CNN", train_size=10000,
                    test_size=1000, settings=SETTINGS, partition_kind="legacy_iid",
                    partition_seed=42, rounds=args.rounds, eval_every=args.eval_every,
                    eval_batch_size=args.eval_batch_size, seeds=args.seeds,
                    variants=args.variants, aggregators=args.aggregators, attacks=args.attacks,
                    data_sha256=data_hashes, source_sha256=sources,
                    train_objective="mean honest local CE including overlap multiplicities + lambda*L1(all parameters)",
                    fresh_reproduction=True, sampled_history_output=False)
    manifest_path = args.out / "manifest.json"
    manifest = dict(schema=SCHEMA, protocol=protocol, protocol_sha256=digest(protocol),
                    runs=[], initialization_sha256_by_seed={})
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("schema") != SCHEMA or saved.get("protocol_sha256") != manifest["protocol_sha256"]:
            raise ValueError("Existing experiment settings or sources differ. Choose a fresh --out.")
        manifest = saved
    elif any(path.name != ".run.lock" for path in args.out.iterdir()):
        raise FileExistsError("Nonempty output has no compatible manifest")
    finished = {}
    expected_keys = {(a, k, v, s) for a in args.aggregators for k in args.attacks
                     for v in args.variants for s in args.seeds}
    for item in manifest["runs"]:
        key = tuple(item[name] for name in ("aggregator", "attack", "variant", "seed"))
        if (key not in expected_keys or key in finished
                or file_hash(args.out / item["metrics"]) != item["metrics_sha256"]):
            raise ValueError("Duplicate or changed completed run")
        if item.get("status") not in ("completed", "diverged"):
            raise ValueError("Unexpected run status")
        if item["status"] == "completed":
            if file_hash(args.out / item["final_model"]) != item["final_model_sha256"]:
                raise ValueError("Saved final model changed")
        finished[key] = item
    train, test = load_mnist(args.data_root)
    partitions = make_partition(len(train), 20, 42, "legacy_iid")
    partition_hash = partition_arrays_sha256(partitions)
    if manifest.get("partition_sha256", partition_hash) != partition_hash:
        raise ValueError("Paired reference partition changed")
    manifest["partition_sha256"] = partition_hash
    write_json(args.out / "client_indices.json", [part.tolist() for part in partitions])
    write_json(manifest_path, manifest)
    for seed in args.seeds:
        for aggregator in args.aggregators:
            for attack in args.attacks:
                for variant in args.variants:
                    key = aggregator, attack, variant, seed
                    if key in finished:
                        print("Reusing {} {} {} seed={}".format(*key), flush=True)
                        continue
                    result = run_one(args, aggregator, attack, variant, seed, train,
                                     test, partitions, manifest, manifest_path)
                    manifest["runs"].append(result)
                    write_json(manifest_path, manifest)
    print("Recorded {} runs. Manifest: {}".format(len(manifest["runs"]), manifest_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "mnist_ablation")
    parser.add_argument("--data-root", type=Path, default=HERE / "data")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--aggregators", nargs="+", choices=AGGREGATORS, default=list(AGGREGATORS))
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    args = parser.parse_args()
    if min(args.rounds, args.eval_every, args.eval_batch_size, args.threads) < 1:
        parser.error("Rounds, evaluation sizes and threads must be positive")
    if any(seed < 0 or seed >= 2**32 - 200000 for seed in args.seeds):
        parser.error("Seed outside the supported generator range")
    if any(len(set(values)) != len(values)
           for values in (args.seeds, args.variants, args.aggregators, args.attacks)):
        parser.error("Selections must contain distinct values")
    args.device = torch.device(args.device)
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out):
        run(args)


if __name__ == "__main__":
    main()

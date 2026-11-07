"""MNIST CNN comparison with 100 clients and 45 Byzantine clients."""

import argparse
from contextlib import contextmanager, redirect_stdout
import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from legacy_comparison import METHODS, METHOD_CLASS_MAP, make_config
from mnist_data import PREPROCESSING, load_mnist, mnist_file_hashes
from model.cnn import CNN
from utils.dataset import split_iid


AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF-proxy", "ALIE")
SEEDS = (42, 43, 44)
SHARED_SEED = 42
CLIENTS = 100
BYZANTINE = 45
BATCH_SIZE = 10
TRAIN_SIZE = 10_000
TEST_SIZE = 1_000


def original_attack_name(attack):
    return "LF" if attack == "LF-proxy" else attack


class NumericalDivergence(FloatingPointError):
    """A run reached a non-finite evaluation value."""

    def __init__(self, round_number, detail):
        super().__init__(f"Round {round_number}: {detail}")
        self.round_number = round_number


class RoundAndAccuracy:
    """Record each test evaluation already performed by the original loop."""

    def configure_metrics(self):
        self.observed_round = 0
        self.metrics_rows = []

    def test(self):
        loss, accuracy = super().test()
        self.observed_round += 1
        if not (math.isfinite(loss) and math.isfinite(accuracy)):
            raise NumericalDivergence(self.observed_round,
                                      f"non-finite test metric (loss={loss}, accuracy={accuracy})")
        self.metrics_rows.append(dict(round=self.observed_round, test_accuracy=accuracy))
        return loss, accuracy


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("round", "test_accuracy"))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@contextmanager
def output_lock(out):
    # Server execution is on Linux. flock is released automatically on exit,
    # including after an interruption. The persistent file is just the lock target.
    import fcntl

    with (out / ".run.lock").open("a", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An experiment is already running in {out}") from error
        yield


def run_one(args, method, aggregator, attack, seed, test, client_data, model, run_dir):
    cls = type("Instrumented" + METHOD_CLASS_MAP[method].__name__,
               (RoundAndAccuracy, METHOD_CLASS_MAP[method]), {})
    config = make_config(method, aggregator, original_attack_name(attack), BATCH_SIZE, BYZANTINE)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    divergence = None
    with (run_dir / "training.log").open("a", encoding="utf-8") as log, redirect_stdout(log):
        print("\n--- Starting run attempt ---", flush=True)
        learner = cls(epoch_num=args.rounds, client_num=CLIENTS, client_dataset_list=client_data,
                      test_dataset=test, model=copy.deepcopy(model), model_save_path=None,
                      device=device, config=config)
        learner.configure_metrics()
        try:
            learner.train()
        except NumericalDivergence as error:
            divergence = error.round_number, str(error)
            print(f"Numerical divergence: {error}", flush=True)

    terminal_round = args.rounds if divergence is None else divergence[0]
    last_valid_round = terminal_round if divergence is None else terminal_round - 1
    expected_rounds = list(range(1, last_valid_round + 1))
    if learner.observed_round != terminal_round or [r["round"] for r in learner.metrics_rows] != expected_rounds:
        raise RuntimeError("Original training did not emit the expected metric rounds")
    write_csv(run_dir / "metrics.csv", learner.metrics_rows)
    result = dict(
        status="completed" if divergence is None else "diverged",
        final_test_accuracy=learner.metrics_rows[-1]["test_accuracy"] if divergence is None else None,
    )
    if divergence is not None:
        result.update(first_nonfinite_round=terminal_round,
                      last_valid_eval_round=last_valid_round,
                      divergence_reason=divergence[1])
    return result


def run_grid(args):
    manifest_path = args.out / "manifest.json"
    config = dict(
        dataset="MNIST", model="original one-channel CNN",
        clients=CLIENTS, byzantine_clients=BYZANTINE, batch_size=BATCH_SIZE,
        byzantine_ratio=BYZANTINE / CLIENTS,
        train_size=TRAIN_SIZE, test_size=TEST_SIZE,
        client_sample_count=TRAIN_SIZE // CLIENTS,
        rounds=args.rounds, metrics=["round", "test_accuracy"],
        aggregators=args.aggregators, attacks=args.attacks, methods=METHODS,
        seeds=args.seeds, partition_seed=SHARED_SEED, model_init_seed=SHARED_SEED,
        partition_policy="original split_iid: independent client subsets, overlap allowed",
        preprocessing=PREPROCESSING, dataset_sha256=mnist_file_hashes(args.data_root),
        device=args.device, torch_version=str(torch.__version__),
        method_hyperparameters={
            method: {key: value for key, value in
                     make_config(method, "RFA", "SF", BATCH_SIZE, BYZANTINE).items()
                     if key not in ("robust_agg", "attack_type")}
            for method in METHODS
        },
    )
    manifest = dict(schema_version=2, config=config, runs=[])
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 2 or manifest.get("config") != config:
            raise ValueError("Existing output uses a different configuration. Choose a new --out.")

    recorded = {}
    for run in manifest["runs"]:
        key = (run["seed"], run["aggregator"], run["attack"], run["method"])
        if key in recorded or not (args.out / run["metrics"]).is_file():
            raise ValueError(f"Duplicate or missing metrics for recorded run {key}")
        if run.get("status", "completed") not in ("completed", "diverged"):
            raise ValueError(f"Invalid status for recorded run {key}")
        recorded[key] = run
    grid = [(s, a, k, m) for s in args.seeds for a in args.aggregators
            for k in args.attacks for m in METHODS]
    if set(recorded) - set(grid):
        raise ValueError("Existing manifest contains a run outside this grid")
    if len(recorded) == len(grid):
        print(f"All {len(grid)} runs already recorded in {manifest_path}.")
        return

    train, test = load_mnist(args.data_root, TRAIN_SIZE, TEST_SIZE)
    np.random.seed(SHARED_SEED)
    client_data = split_iid(train, CLIENTS)
    torch.manual_seed(SHARED_SEED)
    model = CNN(in_channels=1, num_classes=10, model_path=None)
    partition = [client.sample_index_list.tolist() for client in client_data]
    write_json(args.out / "client_indices.json", partition)
    write_json(manifest_path, manifest)

    for number, key in enumerate(grid, start=1):
        seed, aggregator, attack, method = key
        label = f"[{number}/{len(grid)}] {aggregator} | {attack} | {method} | seed {seed}"
        if key in recorded:
            status = recorded[key].get("status", "completed")
            print(f"{label} — {status}, skipping", flush=True)
            continue
        print(label, flush=True)
        relative = Path("runs") / aggregator / attack / method / f"seed_{seed}"
        run_dir = args.out / relative
        run_dir.mkdir(parents=True, exist_ok=True)
        result = run_one(args, method, aggregator, attack, seed,
                         test, client_data, model, run_dir)
        manifest["runs"].append(dict(
            aggregator=aggregator, attack=attack, method=method, seed=seed,
            metrics=(relative / "metrics.csv").as_posix(),
            **result,
        ))
        write_json(manifest_path, manifest)
        if result["status"] == "diverged":
            print(f"  Diverged. {result['divergence_reason']}. Continuing with the next run.", flush=True)
        else:
            print(f"  Test accuracy {result['final_test_accuracy']:.4f}", flush=True)
    diverged = sum(run.get("status") == "diverged" for run in manifest["runs"])
    print(f"Recorded {len(grid)} runs ({len(grid) - diverged} completed, {diverged} diverged). "
          f"Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("results/mnist_cnn_100clients_round_accuracy"))
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--aggregators", nargs="+", choices=AGGREGATORS, default=list(AGGREGATORS))
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for selection in (args.aggregators, args.attacks, args.seeds):
        if len(selection) != len(set(selection)):
            parser.error("Aggregator, attack and seed selections must not contain duplicates")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**32)")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the server's PyTorch build and visible GPUs.")
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out):
        run_grid(args)


if __name__ == "__main__":
    main()

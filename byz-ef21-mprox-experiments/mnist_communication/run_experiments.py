"""Replay the original MNIST CNN comparison with additional instrumentation."""

import argparse
from contextlib import contextmanager, redirect_stdout
import copy
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from communication import CommunicationLedger
from legacy_comparison import METHODS, METHOD_CLASS_MAP, make_config
from mnist_data import PREPROCESSING, load_mnist, mnist_file_hashes
from model.cnn import CNN
from utils.dataset import split_iid


AGGREGATORS = ("RFA", "CWTM")
ATTACKS = ("SF", "IPM", "LF-proxy", "ALIE")
SEEDS = (42, 43, 44)
SHARED_SEED = 42
CLIENTS = 20
BYZANTINE = 9
BATCH_SIZE = 10
TRAIN_SIZE = 10_000
TEST_SIZE = 1_000
INITIAL_GRADIENT_METHODS = ("Byz-VR-MARINA", "Byz-EF21-SGDM", "Byz-EF21-MPROX")


def original_attack_name(attack):
    return "LF" if attack == "LF-proxy" else attack


class NumericalDivergence(FloatingPointError):
    """A run reached a non-finite evaluation value."""

    def __init__(self, round_number, detail):
        super().__init__(f"Round {round_number}: {detail}")
        self.round_number = round_number


class CommunicationAndAccuracy:
    """Observe the original methods at their post-attack and test boundaries."""

    def configure_metrics(self, train_dataset, eval_every, method):
        self.train_dataset = train_dataset
        self.eval_every = eval_every
        dimension = sum(p.numel() for p in self.get_latest_model().parameters())
        self.ledger = CommunicationLedger(self.client_num, dimension)
        self.communication_rows = [self.ledger.snapshot()]
        self.metrics_rows = []
        messages = []
        if method in INITIAL_GRADIENT_METHODS:
            gradients = [client["server_g_vec"] for client in self.client_config_list]
            messages = self.message_metadata(gradients, "dense_initial_gradient")
        self.ledger.record_initialization(messages)
        self.record_accuracy()

    def message_metadata(self, vectors, payload_kind):
        if any(v.ndim != 1 or v.numel() != self.ledger.dimension or v.dtype != torch.float32
               for v in vectors):
            raise ValueError("Expected a flattened FP32 upload of model dimension")
        counts = torch.stack([torch.count_nonzero(v) for v in vectors]).tolist()
        return [dict(client_id=i, nnz=nnz, is_byzantine=i < self.config["attack_num"],
                     payload_kind=payload_kind)
                for i, nnz in enumerate(counts)]

    def _apply_attack(self, recv, msg_key="c_vec"):
        super()._apply_attack(recv, msg_key)
        if [pkg["index"] for pkg in recv] != list(range(self.client_num)):
            raise ValueError("Expected one message per client in the original upload order")
        kind = "marina_accumulated_estimate" if msg_key == "g_new_vec" else msg_key
        messages = self.message_metadata([pkg[msg_key] for pkg in recv], kind)
        row = self.ledger.record_round(self.ledger.round + 1, messages)
        self.communication_rows.append(row)

    @torch.inference_mode()
    def record_accuracy(self, test_loss=None, test_accuracy=None):
        model = self.get_latest_model()
        was_training = model.training
        model.eval()
        try:
            correct = torch.zeros((), device=self.device, dtype=torch.long)
            finite = torch.ones((), device=self.device, dtype=torch.bool)
            # Direct tensor slices preserve the original training RNG stream.
            for start in range(0, len(self.train_dataset), 256):
                images = self.train_dataset.data[start:start + 256].to(self.device)
                labels = self.train_dataset.targets[start:start + 256].to(self.device)
                logits = model(images)
                finite &= torch.isfinite(logits).all()
                correct += (logits.argmax(dim=1) == labels).sum()
            if not finite.item():
                raise NumericalDivergence(self.ledger.round, "non-finite training evaluation logits")
            accuracy = correct.item() / len(self.train_dataset)
        finally:
            model.train(was_training)
        self.metrics_rows.append(dict(
            round=self.ledger.round,
            cumulative_upload_bits_total=self.ledger.total_bits,
            cumulative_upload_bits_per_client=self.ledger.total_bits / self.client_num,
            train_accuracy=accuracy,
            test_accuracy=test_accuracy,
            test_loss=test_loss,
        ))

    def test(self):
        loss, accuracy = super().test()
        round_number = self.ledger.round
        if not (math.isfinite(loss) and math.isfinite(accuracy)):
            raise NumericalDivergence(round_number, f"non-finite test metric (loss={loss}, accuracy={accuracy})")
        if round_number % self.eval_every == 0 or round_number == self.epoch_num:
            self.record_accuracy(loss, accuracy)
        return loss, accuracy


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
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


def run_one(args, method, aggregator, attack, seed, train, test, client_data, model, run_dir):
    cls = type("Instrumented" + METHOD_CLASS_MAP[method].__name__,
               (CommunicationAndAccuracy, METHOD_CLASS_MAP[method]), {})
    config = make_config(method, aggregator, original_attack_name(attack), BATCH_SIZE, BYZANTINE)
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.perf_counter()
    divergence = None
    with (run_dir / "training.log").open("a", encoding="utf-8") as log, redirect_stdout(log):
        print("\n--- Starting run attempt ---", flush=True)
        learner = cls(epoch_num=args.rounds, client_num=CLIENTS, client_dataset_list=client_data,
                      test_dataset=test, model=copy.deepcopy(model), model_save_path=None,
                      device=torch.device(args.device), config=config)
        learner.configure_metrics(train, args.eval_every, method)
        try:
            learner.train()
        except NumericalDivergence as error:
            divergence = error.round_number, str(error)
            print(f"Numerical divergence: {error}", flush=True)

    expected_rounds = sorted({*range(0, args.rounds + 1, args.eval_every), args.rounds})
    terminal_round = args.rounds if divergence is None else divergence[0]
    if divergence is not None:
        expected_rounds = [r for r in expected_rounds if r < terminal_round]
    if learner.ledger.round != terminal_round or [r["round"] for r in learner.metrics_rows] != expected_rounds:
        raise RuntimeError("Original training did not emit the expected metric rounds")
    write_csv(run_dir / "metrics.csv", learner.metrics_rows)
    write_csv(run_dir / "communication_by_round.csv", learner.communication_rows)
    write_json(run_dir / "initialization_communication.json", learner.ledger.initialization)
    result = dict(
        status="completed" if divergence is None else "diverged",
        final_train_accuracy=learner.metrics_rows[-1]["train_accuracy"] if divergence is None else None,
        wall_seconds=time.perf_counter() - started,
    )
    if divergence is not None:
        result.update(first_nonfinite_round=terminal_round,
                      last_valid_eval_round=learner.metrics_rows[-1]["round"],
                      divergence_reason=divergence[1])
    return result


def run_grid(args):
    manifest_path = args.out / "manifest.json"
    config = dict(
        dataset="MNIST", model="original one-channel CNN",
        clients=CLIENTS, byzantine_clients=BYZANTINE, batch_size=BATCH_SIZE,
        train_size=TRAIN_SIZE, test_size=TEST_SIZE,
        rounds=args.rounds, eval_every=args.eval_every,
        aggregators=args.aggregators, attacks=args.attacks, methods=METHODS,
        seeds=args.seeds, partition_seed=SHARED_SEED, model_init_seed=SHARED_SEED,
        partition_policy="original split_iid: independent client subsets, overlap allowed",
        training_accuracy_pool="first 10000 MNIST training examples, each counted once",
        preprocessing=PREPROCESSING, dataset_sha256=mnist_file_hashes(args.data_root),
        device=args.device, torch_version=str(torch.__version__),
        communication="post-attack cumulative logical uplink / total clients; min(64*nnz,32*d) per vector",
        method_hyperparameters={
            method: {key: value for key, value in
                     make_config(method, "RFA", "SF", BATCH_SIZE, BYZANTINE).items()
                     if key not in ("robust_agg", "attack_type")}
            for method in METHODS
        },
    )
    manifest = dict(schema_version=1, config=config, runs=[])
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("config") != config:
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
                         train, test, client_data, model, run_dir)
        manifest["runs"].append(dict(
            aggregator=aggregator, attack=attack, method=method, seed=seed,
            metrics=(relative / "metrics.csv").as_posix(),
            communication_by_round=(relative / "communication_by_round.csv").as_posix(),
            initialization_communication=(relative / "initialization_communication.json").as_posix(),
            **result,
        ))
        write_json(manifest_path, manifest)
        if result["status"] == "diverged":
            print(f"  Diverged. {result['divergence_reason']}. Continuing with the next run.", flush=True)
        else:
            print(f"  Train accuracy {result['final_train_accuracy']:.4f} in {result['wall_seconds']:.1f}s", flush=True)
    diverged = sum(run.get("status") == "diverged" for run in manifest["runs"])
    print(f"Recorded {len(grid)} runs ({len(grid) - diverged} completed, {diverged} diverged). "
          f"Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("results/mnist_cnn_communication"))
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--aggregators", nargs="+", choices=AGGREGATORS, default=list(AGGREGATORS))
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    if args.rounds < 1 or args.eval_every < 1:
        parser.error("--rounds and --eval-every must be positive")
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

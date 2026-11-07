"""Isolate the momentum estimator in Byz-EF21-MPROX on MNIST.

Compare STORM (full), normalized heavy-ball, and no momentum while keeping
Top-k, EF21, the L1 proximal step, and the experimental settings identical.
The full experiment uses the paper settings; --quick is a small CPU/GPU check.

    python train_momentum_ablation.py --model linear
    python train_momentum_ablation.py --model cnn
    python train_momentum_ablation.py --quick --cpu
    python train_momentum_ablation.py --model linear --plot_only

beta is the fresh-gradient weight: heavy-ball retains 1-beta of its history,
matching the history coefficient in STORM. It is not the beta convention used
by the separate ByzEF21_SGDM baseline. Results compare communication rounds,
not equal gradient-computation budgets (STORM uses two gradients per update).
"""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "STORM (full)": "storm",
    "Heavy-ball": "heavy_ball",
    "No momentum": "none",
}
ATTACKS = {"SF": "sign_flip", "IPM": "ipm", "LF": "label_flip", "ALIE": "alie"}
AGGREGATORS = {"RFA": "rfa", "CWMed": "cwmed", "CWTM": "cwtm"}
METRICS = ("train_loss", "test_loss", "test_acc")


def write_json(path, payload):
    """Replace a complete checkpoint atomically; never overwrite another run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def make_config(args, variant, aggregator, attack, seed):
    """Only momentum_type changes between the three variants."""
    return {
        "momentum_type": VARIANTS[variant],
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "beta": args.beta,
        "compress_method": "topk",
        "compress_ratio": args.compress_ratio,
        "prox_type": "l1",
        "prox_lam": args.prox_lam,
        "robust_agg": AGGREGATORS[aggregator],
        "assumed_byz": args.attack_num,
        "byzantine_attack": args.attack_num > 0,
        "attack_num": args.attack_num,
        "attack_type": ATTACKS[attack],
        # Independent loader generators keep minibatches paired across modes.
        "data_seed": seed,
    }


def load_training_components():
    # Lazy imports let --help and --plot_only run without a training runtime.
    import numpy as np
    import torch
    from torchvision import transforms
    from torchvision.datasets import MNIST
    from model import CNN, Linear
    from train_comparison import ByzEF21MProx_Ext

    class LabelFlippedDataset(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index):
            image, label = self.dataset[index]
            return image, 9 - int(label)

    class MomentumAblation(ByzEF21MProx_Ext):
        def _apply_attack(self, received, msg_key="c_vec"):
            # LF corrupts labels on Byzantine clients, including initialization.
            # Do not also apply the legacy negative-mean upload approximation.
            if self.config["attack_type"] != "label_flip":
                super()._apply_attack(received, msg_key)

    return np, torch, transforms, MNIST, CNN, Linear, LabelFlippedDataset, MomentumAblation


def get_partition(path, pool_size, clients, seed, np, force=False):
    """Replay saved indices; follow the existing independent IID sampling rule."""
    specification = {
        "rule": "independent_uniform_sampling_without_replacement_within_client",
        "pool_size": pool_size,
        "clients": clients,
        "samples_per_client": pool_size // clients,
        "partition_seed": seed,
        "cross_client_overlap_allowed": True,
    }
    if path.exists() and not force:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("specification") != specification:
            raise ValueError("Saved partition settings differ; use a new --out directory.")
        indices = saved.get("client_indices", [])
    else:
        rng = np.random.RandomState(seed)
        indices = [
            rng.choice(pool_size, specification["samples_per_client"], replace=False).tolist()
            for _ in range(clients)
        ]
    if len(indices) != clients:
        raise ValueError("Saved partition has an incorrect client count.")
    for client_indices in indices:
        if (len(client_indices) != specification["samples_per_client"]
                or len(set(client_indices)) != len(client_indices)
                or any(not isinstance(i, int) or i < 0 or i >= pool_size for i in client_indices)):
            raise ValueError("Saved partition contains invalid sample indices.")
    payload = {"specification": specification, "client_indices": indices}
    if not path.exists() or force:
        write_json(path, payload)
    return indices, digest(payload)


def compute_averages(raw_data, config):
    import numpy as np
    averaged = {}
    for aggregator in config["aggregators"]:
        for attack in config["attacks"]:
            combination = "{}|{}".format(aggregator, attack)
            averaged[combination] = {}
            for variant in VARIANTS:
                records = [
                    raw_data.get(str(seed), {}).get(combination, {}).get(variant)
                    for seed in config["seeds"]
                ]
                records = [record for record in records if record is not None]
                entry = {"n_runs": len(records)}
                for metric in METRICS:
                    if not records:
                        mean, std = np.array([]), np.array([])
                    else:
                        values = np.asarray([record[metric] for record in records], dtype=float)
                        if values.shape != (len(records), config["epochs"]):
                            raise ValueError("Incomplete metric history in checkpoint.")
                        mean = values.mean(axis=0)
                        std = values.std(axis=0, ddof=1) if len(records) > 1 else np.zeros_like(mean)
                    entry[metric] = mean.tolist()
                    entry[metric + "_std"] = std.tolist()
                    entry[metric + "_sem"] = (std / math.sqrt(max(1, len(records)))).tolist()
                averaged[combination][variant] = entry
    return averaged


def save_results(path, config, raw_data):
    payload = {
        "config": config,
        "methods": list(VARIANTS),
        "raw_data": raw_data,
        "averaged": compute_averages(raw_data, config),
    }
    write_json(path, payload)
    return payload


def save_summary(path, results):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "aggregator", "attack", "variant", "n_runs", "final_test_acc_mean",
            "final_test_acc_std", "final_test_acc_sem", "final_test_loss_mean",
        ])
        for combination, entries in results["averaged"].items():
            aggregator, attack = combination.split("|")
            for variant, entry in entries.items():
                if entry["n_runs"]:
                    writer.writerow([
                        aggregator, attack, variant, entry["n_runs"],
                        entry["test_acc"][-1], entry["test_acc_std"][-1],
                        entry["test_acc_sem"][-1], entry["test_loss"][-1],
                    ])


def run_experiments(args, out_dir):
    (np, torch, transforms, MNIST, CNN, Linear,
     LabelFlippedDataset, MomentumAblation) = load_training_components()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --cpu.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    # These MNIST models have no stochastic layers. The flags also make CUDA
    # kernel selection reproducible across the paired variant runs.
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Lambda(lambda image: image.reshape(-1)),
    ]) if args.model == "linear" else transforms.Compose([
        transforms.Resize((32, 32)), transforms.ToTensor(),
    ])
    training_set = MNIST(str(args.data_root), train=True, transform=transform, download=args.download)
    test_set = MNIST(str(args.data_root), train=False, transform=transform, download=args.download)
    train_size = len(training_set) if args.data_ceil <= 0 else min(args.data_ceil, len(training_set))
    test_size = len(test_set) if args.test_ceil <= 0 else min(args.test_ceil, len(test_set))
    if train_size // args.clients < args.batch_size:
        raise ValueError("Each client must have at least --batch_size samples (drop_last=True).")
    indices, partition_hash = get_partition(
        out_dir / "client_partition.json", train_size, args.clients,
        args.partition_seed, np, args.force,
    )
    clients = [torch.utils.data.Subset(training_set, item) for item in indices]
    test_set = torch.utils.data.Subset(test_set, range(test_size))
    algorithm_source = SOURCE_ROOT / "framework" / "federated" / "ByzEF21MProx.py"
    config = {
        "experiment": "ByzEF21MProx_momentum_ablation_v1",
        "dataset": "mnist", "model": args.model,
        "epochs": args.epochs, "clients": args.clients, "attack_num": args.attack_num,
        "data_ceil": train_size, "test_ceil": test_size,
        "batch_size": args.batch_size, "gamma": args.gamma, "beta": args.beta,
        "beta_convention": "fresh_gradient_weight; history_weight=1-beta",
        "compress_method": "topk", "compress_ratio": args.compress_ratio,
        "prox_type": "l1", "prox_lam": args.prox_lam,
        "aggregators": args.aggregators, "attacks": args.attacks, "seeds": args.seeds,
        "partition_seed": args.partition_seed, "partition_sha256": partition_hash,
        "methods": list(VARIANTS), "momentum_types": VARIANTS,
        "gradient_evaluations_per_client_update": {"storm": 2, "heavy_ball": 1, "none": 1},
        "label_flip_implementation": "first f clients use label 9-y; no upload modification",
        "error_bands": "mean +/- one SEM; std uses ddof=1 for multiple runs",
        "algorithm_sha256": hashlib.sha256(algorithm_source.read_bytes()).hexdigest(),
    }
    result_path = out_dir / "momentum_ablation_results.json"
    raw_data = {}
    if result_path.exists() and not args.force:
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous.get("config") != config:
            raise ValueError("Checkpoint configuration differs; choose a new --out directory or --force.")
        raw_data = previous["raw_data"]
    total = len(VARIANTS) * len(args.aggregators) * len(args.attacks) * len(args.seeds)
    print("{} runs; model={}, device={}, train={}, test={}, samples/client={}".format(
        total, args.model, device, train_size, test_size, len(indices[0])), flush=True)
    print("STORM: 2 gradients/update; heavy-ball and no momentum: 1 gradient/update.", flush=True)
    done = 0
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        base_model = Linear(input_size=784, output_size=10) if args.model == "linear" else CNN(
            in_channels=1, num_classes=10)
        for aggregator in args.aggregators:
            for attack in args.attacks:
                combination = "{}|{}".format(aggregator, attack)
                records = raw_data.setdefault(str(seed), {}).setdefault(combination, {})
                client_datasets = [
                    LabelFlippedDataset(dataset) if attack == "LF" and i < args.attack_num else dataset
                    for i, dataset in enumerate(clients)
                ]
                for variant in VARIANTS:
                    done += 1
                    if variant in records:
                        if any(len(records[variant][metric]) != args.epochs for metric in METRICS):
                            raise ValueError("Incomplete saved run: {} / {}".format(combination, variant))
                        print("[{}/{}] {} seed={} {}: reused".format(
                            done, total, combination, seed, variant), flush=True)
                        continue
                    print("[{}/{}] {} seed={} {}".format(
                        done, total, combination, seed, variant), flush=True)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    learner = MomentumAblation(
                        epoch_num=args.epochs, client_num=args.clients,
                        client_dataset_list=client_datasets, test_dataset=test_set,
                        model=copy.deepcopy(base_model), device=device,
                        config=make_config(args, variant, aggregator, attack, seed),
                    )
                    # Base.start() writes weights to the legacy configured path.
                    # This experiment stores metrics in its explicit output directory.
                    learner.train()
                    record = {
                        metric: [float(value) for value in learner.record_data[field]]
                        for metric, field in [
                            ("train_loss", "epoch_train_loss"),
                            ("test_loss", "epoch_test_loss"),
                            ("test_acc", "epoch_test_score"),
                        ]
                    }
                    if any(not math.isfinite(value) for values in record.values() for value in values):
                        raise RuntimeError("Non-finite metrics: {} / {}".format(combination, variant))
                    records[variant] = record
                    # Save after every completed variant, preserving exact allocation.
                    save_results(result_path, config, raw_data)
                    del learner
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    results = save_results(result_path, config, raw_data)
    save_summary(out_dir / "momentum_ablation_summary.csv", results)
    print("Saved: {}".format(result_path), flush=True)
    return result_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["linear", "cnn"], default="linear")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--attack_num", type=int, default=9)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.1, help="Fresh-gradient weight; HB history weight is 1-beta.")
    parser.add_argument("--prox_lam", type=float, default=1e-3)
    parser.add_argument("--compress_ratio", type=float, default=0.1)
    parser.add_argument("--data_ceil", type=int, default=60000)
    parser.add_argument("--test_ceil", type=int, default=10000)
    parser.add_argument("--partition_seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--aggregators", choices=list(AGGREGATORS), nargs="+", default=list(AGGREGATORS))
    parser.add_argument("--attacks", choices=list(ATTACKS), nargs="+", default=list(ATTACKS))
    parser.add_argument("--data_root", type=Path, default=SOURCE_ROOT.parent / "datasets")
    parser.add_argument("--download", action="store_true", help="Download MNIST only if explicitly requested.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu", action="store_const", const="cpu", dest="device")
    parser.add_argument("--quick", action="store_true", help="3 variants, 3 rounds, 4 clients, one seed, RFA+SF.")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--no_plot", action="store_true")
    parser.add_argument("--force", action="store_true", help="Replace this output directory's run and partition files.")
    args = parser.parse_args(argv)
    if args.quick:
        args.epochs, args.clients, args.attack_num = 3, 4, 1
        args.data_ceil, args.test_ceil = 256, 128
        args.seeds, args.aggregators, args.attacks = [42], ["RFA"], ["SF"]
    for name in ("epochs", "clients", "batch_size"):
        if getattr(args, name) <= 0:
            parser.error("--{} must be positive".format(name))
    if args.attack_num < 0 or 2 * args.attack_num >= args.clients:
        parser.error("Require 0 <= attack_num < clients/2.")
    if not 0 < args.beta <= 1 or not 0 < args.compress_ratio <= 1:
        parser.error("--beta and --compress_ratio must be in (0, 1].")
    if args.gamma <= 0 or args.prox_lam < 0:
        parser.error("--gamma must be positive and --prox_lam nonnegative.")
    if any(seed < 0 or seed >= 2 ** 32 for seed in args.seeds + [args.partition_seed]):
        parser.error("Seeds must be in [0, 2**32).")
    for name in ("seeds", "aggregators", "attacks"):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error("--{} cannot contain duplicates.".format(name))
    return args


def main(argv=None):
    args = parse_args(argv)
    out_dir = (args.out if args.out is not None else
               SOURCE_ROOT.parent / "runs_momentum_ablation" / ("quick_" + args.model if args.quick else args.model))
    out_dir = out_dir.resolve()
    result_path = out_dir / "momentum_ablation_results.json"
    if args.plot_only:
        if not result_path.exists():
            raise FileNotFoundError("No results to plot: {}".format(result_path))
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        result_path = run_experiments(args, out_dir)
    if not args.no_plot:
        from plot_momentum_ablation import plot_results
        plot_results(result_path, out_dir)
    return result_path


if __name__ == "__main__":
    main()

"""Five-seed, four-component ablation on one MNIST Linear/CWTM/IPM task.

No original experiment files are modified. Defaults reuse the independent
momentum experiment's paper settings. --smoke runs all four variants and five
seeds on a separate, small real-MNIST check, not publication results.
"""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

from train_momentum_ablation import digest, get_partition, write_json


SOURCE_ROOT = Path(__file__).resolve().parent
VARIANT_LABELS = {
    "full": "Full MPROX",
    "polyak": "Polyak momentum",
    "subgradient": "L1 subgradient",
    "random_contractive": "Contractive random-k",
}
METRIC_FIELDS = [
    "round", "train_objective", "train_ce", "l1_norm", "l1_penalty",
    "test_accuracy", "test_ce", "update_seconds", "evaluation_seconds",
    "elapsed_seconds",
]


def seed_everything(seed, np, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parameter_hash(model):
    hasher = hashlib.sha256()
    for name, value in model.state_dict().items():
        hasher.update(name.encode("utf-8"))
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def make_variant_config(args, variant, seed):
    return {
        "variant": variant,
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "beta": args.beta,
        "compress_ratio": args.compress_ratio,
        "prox_type": "l1",
        "prox_lam": args.prox_lam,
        "robust_agg": "cwtm",
        "assumed_byz": args.attack_num,
        "byzantine_attack": args.attack_num > 0,
        "attack_num": args.attack_num,
        "attack_type": "ipm",
        "data_seed": seed,
        # A separate stream must not advance the paired batch/model RNGs.
        "compression_seed": 1000000 + seed * args.clients,
    }


def honest_objective_data(features, labels, client_indices, attack_num, torch, device):
    """Cache the exact average of honest local empirical losses, with repeats.

    Pool samples shared by several clients receive their proper multiplicity;
    using the union without these weights would change the objective.
    """
    honest = client_indices[attack_num:]
    weights = torch.zeros(len(features), dtype=torch.float64)
    for indices in honest:
        if not indices:
            raise ValueError("Every honest client must have data.")
        weights.index_add_(
            0, torch.tensor(indices, dtype=torch.long),
            torch.full((len(indices),), 1.0 / (len(honest) * len(indices)), dtype=torch.float64),
        )
    selected = torch.nonzero(weights > 0, as_tuple=False).flatten()
    return (
        features[selected].to(device), labels[selected].to(device),
        weights[selected].to(device),
    )


def evaluate_metrics(model, objective_data, test_data, lam, batch_size, torch):
    """Full honest empirical CE + the SAME L1 term for every variant."""
    functional = torch.nn.functional
    objective_x, objective_y, weights = objective_data
    test_x, test_y = test_data
    was_training = model.training
    model.eval()
    with torch.no_grad():
        ce = torch.zeros((), dtype=torch.float64, device=objective_x.device)
        for start in range(0, len(objective_y), batch_size):
            stop = start + batch_size
            losses = functional.cross_entropy(
                model(objective_x[start:stop]), objective_y[start:stop], reduction="none",
            )
            ce += (losses.to(torch.float64) * weights[start:stop]).sum()
        # The inherited model and proximal operator regularize biases too.
        l1_norm = sum(parameter.detach().abs().sum(dtype=torch.float64)
                      for parameter in model.parameters())
        test_loss = torch.zeros((), dtype=torch.float64, device=test_x.device)
        correct = torch.zeros((), dtype=torch.long, device=test_x.device)
        for start in range(0, len(test_y), batch_size):
            stop = start + batch_size
            logits = model(test_x[start:stop])
            test_loss += functional.cross_entropy(
                logits, test_y[start:stop], reduction="none",
            ).to(torch.float64).sum()
            correct += (logits.argmax(dim=1) == test_y[start:stop]).sum()
        ce_value, l1_value = ce.item(), l1_norm.item()
        values = {
            "train_ce": ce_value, "l1_norm": l1_value,
            "l1_penalty": lam * l1_value,
            "train_objective": ce_value + lam * l1_value,
            "test_accuracy": correct.item() / len(test_y),
            "test_ce": test_loss.item() / len(test_y),
        }
    model.train(was_training)
    if any(not math.isfinite(value) for value in values.values()):
        raise RuntimeError("A non-finite measured objective/accuracy was encountered.")
    return values


def source_fingerprints():
    paths = [
        "train_component_ablation.py", "train_momentum_ablation.py", "train_comparison.py",
        "framework/federated/component_ablation.py", "framework/federated/ByzEF21MProx.py",
        "model/linear.py", "utils/dataset.py",
    ]
    return {name: hashlib.sha256((SOURCE_ROOT / name).read_bytes()).hexdigest() for name in paths}


def load_data(args, torch):
    from torchvision.datasets import MNIST
    train = MNIST(str(args.data_root), train=True, download=args.download)
    test = MNIST(str(args.data_root), train=False, download=args.download)
    train_size = len(train) if args.data_ceil <= 0 else min(args.data_ceil, len(train))
    test_size = len(test) if args.test_ceil <= 0 else min(args.test_ceil, len(test))
    # Exactly the existing flat-MNIST ToTensor preprocessing, cached once.
    x_train = train.data[:train_size].reshape(train_size, 784).to(torch.float32).div_(255.0)
    y_train = train.targets[:train_size].to(torch.long)
    x_test = test.data[:test_size].reshape(test_size, 784).to(torch.float32).div_(255.0)
    y_test = test.targets[:test_size].to(torch.long)
    return x_train, y_train, x_test, y_test


def assert_complete_run(run, epochs, expected_hash):
    metrics = run.get("metrics", [])
    if (run.get("status") != "complete"
            or [record.get("round") for record in metrics] != list(range(epochs + 1))
            or run.get("initialization_sha256") != expected_hash):
        raise ValueError("Saved run does not match its initialization or complete round history.")
    for record in metrics:
        for key in METRIC_FIELDS:
            if key not in record or not math.isfinite(record[key]):
                raise ValueError("Invalid saved metric: {}".format(key))


def run_one(args, variant, seed, model, client_datasets, test_dataset,
            objective_data, test_data, device, out_dir, attempt, np, torch):
    from framework.federated.component_ablation import ComponentAblation
    from framework.federated.ByzEF21MProx import vec_to_params
    log_dir = out_dir / "logs" / ("seed_{}".format(seed)) / variant
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = "attempt_{:03d}".format(attempt)
    csv_path, text_path = log_dir / (stem + ".csv"), log_dir / (stem + ".log")
    run = {
        "status": "running", "attempt": attempt,
        "csv_log": str(csv_path.relative_to(out_dir)),
        "text_log": str(text_path.relative_to(out_dir)),
        "seed": seed, "variant": variant, "metrics": [],
        "initialization_sha256": parameter_hash(model),
        "gradient_evaluations_per_client_update": 1 if variant == "polyak" else 2,
    }
    learner = None
    seed_everything(seed, np, torch)
    synchronize(torch, device)
    started = time.perf_counter()
    update_total, evaluation_total = 0.0, 0.0
    with csv_path.open("w", newline="", encoding="utf-8") as csv_stream, \
            text_path.open("w", encoding="utf-8") as text_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        text_stream.write(json.dumps({"run": run, "config": make_variant_config(args, variant, seed)}) + "\n")
        try:
            learner = ComponentAblation(
                epoch_num=args.epochs, client_num=args.clients,
                client_dataset_list=client_datasets, test_dataset=test_dataset,
                model=copy.deepcopy(model), device=device,
                config=make_variant_config(args, variant, seed),
            )
            synchronize(torch, device)
            initialization_seconds = time.perf_counter() - started
            run["compressor"] = learner.compressor_metadata
            for round_index in range(args.epochs + 1):
                update_seconds = 0.0
                if round_index:
                    synchronize(torch, device)
                    update_start = time.perf_counter()
                    t = round_index - 1
                    learner.server_dispatch(t)
                    for client in range(args.clients):
                        learner.client_update(client, t)
                    for client in range(args.clients):
                        learner.client_upload(client, t)
                    learner.server_aggregate(t)
                    synchronize(torch, device)
                    update_seconds = time.perf_counter() - update_start
                    update_total += update_seconds
                synchronize(torch, device)
                evaluation_start = time.perf_counter()
                values = evaluate_metrics(
                    learner.server_config["model"], objective_data, test_data,
                    args.prox_lam, args.eval_batch_size, torch,
                )
                synchronize(torch, device)
                evaluation_seconds = time.perf_counter() - evaluation_start
                evaluation_total += evaluation_seconds
                record = dict(values, **{
                    "round": round_index, "update_seconds": update_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "elapsed_seconds": time.perf_counter() - started,
                })
                writer.writerow(record)
                csv_stream.flush()
                run["metrics"].append(record)
                text_stream.write(json.dumps(record, allow_nan=False) + "\n")
                text_stream.flush()
                if round_index % args.log_every == 0 or round_index == args.epochs:
                    print("seed={} {:18s} round={:4d}/{} J={:.6f} acc={:.4f} elapsed={:.1f}s".format(
                        seed, variant, round_index, args.epochs,
                        record["train_objective"], record["test_accuracy"], record["elapsed_seconds"]), flush=True)
            # Preserve the original output policy separately from the x^t curves.
            history = learner.server_config["x_history"]
            sampled_round = int(np.random.randint(0, len(history)))
            vec_to_params(learner.server_config["model"], history[sampled_round])
            checkpoint = log_dir / (stem + "_sampled_output.pt")
            torch.save({
                "seed": seed, "variant": variant, "sampled_output_round": sampled_round,
                "model_state_dict": {key: value.detach().cpu() for key, value
                                     in learner.server_config["model"].state_dict().items()},
            }, str(checkpoint))
            synchronize(torch, device)
            run.update({
                "status": "complete", "sampled_output_round": sampled_round,
                "sampled_output_checkpoint": str(checkpoint.relative_to(out_dir)),
                "timing": {
                    "initialization_seconds": initialization_seconds,
                    "training_update_seconds": update_total,
                    "evaluation_seconds": evaluation_total,
                    "total_seconds": time.perf_counter() - started,
                },
            })
            text_stream.write(json.dumps({"status": "complete", "timing": run["timing"],
                                         "sampled_output_round": sampled_round}) + "\n")
        except Exception:
            run.update(status="failed", error=traceback.format_exc(), timing={
                "training_update_seconds": update_total, "evaluation_seconds": evaluation_total,
                "total_seconds": time.perf_counter() - started,
            })
            text_stream.write(run["error"])
        finally:
            del learner
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return run


def save_summary(out_dir, results):
    rows = []
    for seed, variants in results["runs"].items():
        for variant, run in variants.items():
            if run.get("status") == "complete":
                final = run["metrics"][-1]
                rows.append(dict(seed=int(seed), variant=variant, **{
                    "final_train_objective": final["train_objective"],
                    "final_test_accuracy": final["test_accuracy"],
                    "training_update_seconds": run["timing"]["training_update_seconds"],
                    "evaluation_seconds": run["timing"]["evaluation_seconds"],
                    "total_seconds": run["timing"]["total_seconds"],
                    "csv_log": run["csv_log"], "text_log": run["text_log"],
                }))
    if rows:
        with (out_dir / "per_seed_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_experiments(args, out_dir):
    # Must precede torch import to enable reproducible CUDA matrix products.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    from model import Linear
    from framework.federated.component_ablation import compressor_spec
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select --device cpu.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    setup_start = time.perf_counter()
    x_train, y_train, x_test, y_test = load_data(args, torch)
    if len(x_train) // args.clients < args.batch_size:
        raise ValueError("Every client must have at least batch_size samples.")
    indices, partition_hash = get_partition(
        out_dir / "client_partition.json", len(x_train), args.clients,
        args.partition_seed, np, force=False,
    )
    training_set = torch.utils.data.TensorDataset(x_train, y_train)
    clients = [torch.utils.data.Subset(training_set, item) for item in indices]
    test_dataset = torch.utils.data.TensorDataset(x_test, y_test)
    objective_data = honest_objective_data(x_train, y_train, indices, args.attack_num, torch, device)
    test_data = x_test.to(device), y_test.to(device)
    config = {
        "experiment": "four_component_ablation_v1", "smoke": args.smoke,
        "dataset": "mnist", "model": "linear", "bias": True,
        "aggregator": "CWTM", "attack": "IPM", "attack_strength": 0.1,
        "clients": args.clients, "attack_num": args.attack_num, "epochs": args.epochs,
        "data_ceil": len(x_train), "test_ceil": len(x_test),
        "batch_size": args.batch_size, "gamma": args.gamma, "beta": args.beta,
        "polyak_history_weight": 1.0 - args.beta,
        "prox_lam": args.prox_lam, "compress_ratio": args.compress_ratio,
        "seeds": args.seeds, "partition_seed": args.partition_seed,
        "partition_sha256": partition_hash,
        "objective": "mean_honest_local_empirical_CE + prox_lam * L1(all_model_parameters_including_bias)",
        "objective_unique_samples": len(objective_data[1]),
        "objective_sample_entries": sum(len(item) for item in indices[args.attack_num:]),
        "compressors": {
            key: compressor_spec(7850, args.compress_ratio, key)
            for key in ("topk", "random_contractive")
        },
        "eval_batch_size": args.eval_batch_size, "threads": args.threads,
        "tuning_budget_per_variant": 0,
        "source_sha256": source_fingerprints(),
        "round_curve_policy": "evaluate x^0 through x^T; preserve random-history output separately",
        "runtime_policy": "synchronized update/evaluation timers; total includes initialization and logging",
    }
    path = out_dir / "component_ablation_results.json"
    if path.exists():
        results = json.loads(path.read_text(encoding="utf-8"))
        if results.get("config") != config:
            raise ValueError("Existing run configuration/source differs; use another --out directory.")
    else:
        results = {"config": config, "variants": VARIANT_LABELS, "runs": {}, "runtime": {}}
    synchronize(torch, device)
    results["runtime"]["latest_setup"] = {
        "setup_seconds": time.perf_counter() - setup_start,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__, "numpy": np.__version__,
    }
    write_json(path, results)
    print("{}: four variants x five seeds = 20 runs; {} rounds each, {} train/{} test, device={}.".format(
        "SMOKE TEST" if args.smoke else "FORMAL EXPERIMENT", args.epochs, len(x_train), len(x_test), device), flush=True)
    print("Honest objective: {} sample entries, {} unique; L1 includes bias.".format(
        config["objective_sample_entries"], config["objective_unique_samples"]), flush=True)
    for seed_index, seed in enumerate(args.seeds):
        seed_everything(seed, np, torch)
        model = Linear(input_size=784, output_size=10)
        initialization_hash = parameter_hash(model)
        per_seed = results["runs"].setdefault(str(seed), {})
        # Rotate order across seeds to limit systematic first-run timing effects.
        keys = list(VARIANT_LABELS)
        offset = seed_index % len(keys)
        order = keys[offset:] + keys[:offset]
        for variant in order:
            previous = per_seed.get(variant, {})
            if previous.get("status") == "complete":
                assert_complete_run(previous, args.epochs, initialization_hash)
                print("seed={} {}: complete, reused".format(seed, variant), flush=True)
                continue
            run = run_one(
                args, variant, seed, model, clients, test_dataset, objective_data, test_data,
                device, out_dir, int(previous.get("attempt", 0)) + 1, np, torch,
            )
            per_seed[variant] = run
            write_json(path, results)
            save_summary(out_dir, results)
            if run["status"] != "complete":
                raise RuntimeError("Run failed; preserved raw logs at {}: {}".format(
                    out_dir / run["text_log"], run["error"]))
    results["status"] = "complete"
    write_json(path, results)
    save_summary(out_dir, results)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--attack_num", type=int, default=9)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.1, help="Polyak fresh-gradient weight, history=1-beta.")
    parser.add_argument("--prox_lam", type=float, default=1e-3)
    parser.add_argument("--compress_ratio", type=float, default=0.1)
    parser.add_argument("--data_ceil", type=int, default=60000)
    parser.add_argument("--test_ceil", type=int, default=10000)
    parser.add_argument("--partition_seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs=5, default=[42, 43, 44, 45, 46])
    parser.add_argument("--eval_batch_size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--data_root", type=Path, default=SOURCE_ROOT.parent / "datasets")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.epochs, args.clients, args.attack_num = 3, 4, 1
        args.data_ceil, args.test_ceil = 256, 128
        args.log_every = 1
    for name in ("epochs", "clients", "batch_size", "eval_batch_size", "threads", "log_every"):
        if getattr(args, name) <= 0:
            parser.error("--{} must be positive.".format(name))
    if not 0 <= args.attack_num < args.clients / 2:
        parser.error("Require 0 <= attack_num < clients/2.")
    for name in ("gamma", "beta", "prox_lam", "compress_ratio"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error("--{} must be positive and finite.".format(name))
    if args.beta > 1 or args.compress_ratio > 1:
        parser.error("--beta and --compress_ratio must not exceed one.")
    if len(set(args.seeds)) != 5 or any(seed < 0 or seed >= 2 ** 32 for seed in args.seeds + [args.partition_seed]):
        parser.error("Five distinct seeds and partition_seed in [0,2**32) are required.")
    return args


def main(argv=None):
    args = parse_args(argv)
    out_dir = (args.out if args.out is not None else SOURCE_ROOT.parent / "runs_component_ablation" /
               ("smoke" if args.smoke else "mnist_linear_cwtm_ipm")).resolve()
    if args.plot_only:
        result_path = out_dir / "component_ablation_results.json"
        if not result_path.exists():
            raise FileNotFoundError(result_path)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        result_path = run_experiments(args, out_dir)
    if not args.no_plot:
        from plot_component_ablation import plot_results
        plot_results(result_path, out_dir)
    print("Results: {}".format(result_path), flush=True)
    return result_path


if __name__ == "__main__":
    main()

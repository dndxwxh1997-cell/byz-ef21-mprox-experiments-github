"""Shared-budget pilot followed by five paired component-ablation seeds.

Adds an independent experiment; original scripts and existing results are read-only.
Pilot selection uses held-out training examples, never official test metrics.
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
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from train_component_ablation import (
    VARIANT_LABELS, evaluate_metrics, honest_objective_data, load_data,
    make_variant_config, parameter_hash, seed_everything, synchronize,
)
from train_momentum_ablation import digest, get_partition, write_json


SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
OLD_RESULTS = BASE / "runs_component_ablation"


def candidate_settings():
    candidates = []
    for gamma in (0.005, 0.01, 0.03):
        for beta in (0.03, 0.1):
            candidates.append(dict(
                id="g{}_b{}".format(str(gamma).replace(".", "p"), str(beta).replace(".", "p")),
                purpose="shared_gamma_beta_selection", gamma=gamma, beta=beta,
                prox_lam=0.001, compress_ratio=0.1,
            ))
    for lam in (0.003, 0.01):
        candidates.append(dict(id="lambda_{}".format(lam), purpose="lambda_sensitivity_only",
                               gamma=0.01, beta=0.1, prox_lam=lam, compress_ratio=0.1))
    for ratio in (0.05, 0.01):
        candidates.append(dict(id="ratio_{}".format(ratio), purpose="compression_sensitivity_only",
                               gamma=0.01, beta=0.1, prox_lam=0.001, compress_ratio=ratio))
    return candidates


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files():
    originals = [
        "train_comparison.py", "train_comparison_impro.py", "train_momentum_ablation.py",
        "train_component_ablation.py", "plot_component_ablation.py", "analyze_component_ablation.py",
        "framework/federated/ByzEF21MProx.py", "framework/federated/component_ablation.py",
        "model/linear.py", "utils/dataset.py",
    ]
    paths = [SOURCE / name for name in originals]
    paths += [path for path in OLD_RESULTS.rglob("*") if path.is_file()]
    return {str(path.resolve()): hash_file(path) for path in paths}


def verify_protected(expected):
    for name, value in expected.items():
        if hash_file(Path(name)) != value:
            raise RuntimeError("Protected original file changed: " + name)


def source_fingerprints():
    names = ["train_component_pilot.py", "component_pilot_metrics.py", "plot_component_pilot.py",
             "framework/federated/instrumented_component_ablation.py"]
    return {name: hash_file(SOURCE / name) for name in names}


def diagnostic_rounds(rounds, every):
    return sorted(set([0, rounds] + list(range(every, rounds + 1, every))))


def prepare_partitions(args, out, pool, np):
    final_indices, partition_hash = get_partition(
        out / "final_client_partition.json", pool, args.clients, 42, np,
    )
    if not args.smoke:
        old = json.loads((OLD_RESULTS / "mnist_linear_cwtm_ipm" /
                          "component_ablation_results.json").read_text(encoding="utf-8"))
        if partition_hash != old["config"]["partition_sha256"]:
            raise ValueError("Final allocation must exactly replay the existing experiment.")
    rng = np.random.RandomState(2718)
    validation = sorted(rng.choice(pool, args.validation_size, replace=False).tolist())
    held_out = set(validation)
    pilot_indices = [[index for index in indices if index not in held_out]
                     for indices in final_indices]
    if min(map(len, pilot_indices)) < args.batch_size:
        raise ValueError("Pilot clients need at least one full batch after validation removal.")
    payload = dict(validation_seed=2718, validation_indices=validation,
                   pilot_client_indices=pilot_indices, final_partition_sha256=partition_hash,
                   pilot_validation_disjoint=True, final_refits_validation=True)
    path = out / "pilot_data_split.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != payload:
        raise ValueError("Saved pilot split differs.")
    if not path.exists():
        write_json(path, payload)
    return final_indices, pilot_indices, validation, partition_hash, digest(payload)


def make_data(indices, features, labels, attack_num, torch, device):
    dataset = torch.utils.data.TensorDataset(features, labels)
    clients = [torch.utils.data.Subset(dataset, row) for row in indices]
    local_data = [(features[row], labels[row]) for row in indices]
    objective = honest_objective_data(features, labels, indices, attack_num, torch, device)
    return clients, local_data, objective


def run_one(args, phase, setting, seed, model, datasets, local_data, objective,
            evaluation, rounds, device, out, attempt, np, torch):
    from component_pilot_metrics import parameter_sparsity, measure_gradient_diagnostics
    from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation
    from framework.federated.ByzEF21MProx import vec_to_params
    variant = setting["variant"]
    directory = out / "logs" / phase / setting["id"] / ("seed_{}".format(seed)) / variant
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "attempt_{:03d}".format(attempt)
    paths = {key: directory / (prefix + suffix) for key, suffix in (
        ("csv_log", ".csv"), ("text_log", ".log"),
        ("compression_client_log", "_compression_clients.csv"),
        ("gradient_log", "_gradient_diagnostics.jsonl"),
    )}
    run = dict(status="running", phase=phase, seed=seed, variant=variant,
               setting={key: value for key, value in setting.items() if key != "variant"},
               attempt=attempt, metrics=[], grad_diagnostics=[],
               initialization_sha256=parameter_hash(model),
               gradient_evaluations_per_client_update=1 if variant == "polyak" else 2,
               **{key: str(path.relative_to(out)) for key, path in paths.items()})
    shared = SimpleNamespace(**dict(vars(args), **{key: setting[key] for key in
                                ("gamma", "beta", "prox_lam", "compress_ratio")}))
    config = make_variant_config(shared, variant, seed)
    seed_everything(seed, np, torch)
    synchronize(torch, device)
    started = time.perf_counter()
    updates = evaluations = diagnostics_time = 0.0
    learner = None
    with paths["csv_log"].open("w", newline="", encoding="utf-8") as raw, \
            paths["text_log"].open("w", encoding="utf-8") as log, \
            paths["compression_client_log"].open("w", newline="", encoding="utf-8") as compression, \
            paths["gradient_log"].open("w", encoding="utf-8") as gradient_log:
        writer = compression_writer = None
        log.write(json.dumps(dict(seed=seed, phase=phase, config=config, rounds=rounds)) + "\n")
        try:
            learner = InstrumentedComponentAblation(
                epoch_num=rounds, client_num=args.clients, client_dataset_list=datasets,
                test_dataset=torch.utils.data.TensorDataset(*[item.cpu() for item in evaluation]),
                model=copy.deepcopy(model), device=device, config=config,
            )
            synchronize(torch, device)
            initialization_time = time.perf_counter() - started
            run["compressor"] = learner.compressor_metadata
            schedule = diagnostic_rounds(rounds, args.diagnostic_every)
            for index in range(rounds + 1):
                update_time = 0.0
                aggregate = {}
                if index:
                    learner.start_round_diagnostics(index)
                    synchronize(torch, device)
                    tick = time.perf_counter()
                    learner.server_dispatch(index - 1)
                    for client in range(args.clients):
                        learner.client_update(client, index - 1)
                    for client in range(args.clients):
                        learner.client_upload(client, index - 1)
                    learner.server_aggregate(index - 1)
                    synchronize(torch, device)
                    update_time = time.perf_counter() - tick
                    updates += update_time
                    observations = learner.round_compression_diagnostics()
                    aggregate = observations["aggregate"]
                    for observation in observations["clients"]:
                        row = dict(observation, round=index)
                        if compression_writer is None:
                            compression_writer = csv.DictWriter(compression, fieldnames=list(row))
                            compression_writer.writeheader()
                        compression_writer.writerow(row)
                    compression.flush()
                synchronize(torch, device)
                tick = time.perf_counter()
                values = evaluate_metrics(learner.server_config["model"], objective, evaluation,
                                          setting["prox_lam"], args.eval_batch_size, torch)
                values.update(parameter_sparsity(learner.server_config["model"], torch,
                                                near_zero_threshold=1e-5))
                synchronize(torch, device)
                evaluation_time = time.perf_counter() - tick
                evaluations += evaluation_time
                if phase == "pilot":
                    values["validation_ce"] = values.pop("test_ce")
                    values["validation_accuracy"] = values.pop("test_accuracy")
                diagnostic_time = 0.0
                if index in schedule:
                    synchronize(torch, device)
                    tick = time.perf_counter()
                    measured = measure_gradient_diagnostics(
                        learner, local_data, setting["prox_lam"], torch,
                        batch_size=args.eval_batch_size, mapping_step=0.01,
                    )
                    synchronize(torch, device)
                    diagnostic_time = time.perf_counter() - tick
                    diagnostics_time += diagnostic_time
                    measured = dict(round=index, **measured)
                    run["grad_diagnostics"].append(measured)
                    gradient_log.write(json.dumps(measured, allow_nan=False) + "\n")
                    gradient_log.flush()
                record = dict(values, round=index, update_seconds=update_time,
                              evaluation_seconds=evaluation_time, diagnostic_seconds=diagnostic_time,
                              elapsed_seconds=time.perf_counter() - started,
                              compression_relative_error=aggregate.get("compression_error_ratio_micro"),
                              compression_delta_sq_sum=aggregate.get("delta_squared_norm_sum"),
                              compression_error_sq_sum=aggregate.get("compression_error_squared_norm_sum"),
                              tracking_mse=aggregate.get("ef21_tracking_mse_per_coordinate_mean"),
                              storm_vs_polyak_delta_norm=aggregate.get("storm_vs_polyak_delta_norm_mean"),
                              gradient_drift_norm=aggregate.get("gradient_drift_norm_mean"))
                if any(isinstance(value, float) and not math.isfinite(value)
                       for value in record.values()):
                    raise RuntimeError("Nonfinite diagnostic or metric.")
                if writer is None:
                    writer = csv.DictWriter(raw, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                raw.flush()
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                run["metrics"].append(record)
                if index % args.log_every == 0 or index == rounds:
                    accuracy = record.get("test_accuracy", record.get("validation_accuracy"))
                    print("{} {} seed={} {:18s} {}/{} J={:.6f} acc={:.4f} time={:.1f}s".format(
                        phase, setting["id"], seed, variant, index, rounds,
                        record["train_objective"], accuracy, record["elapsed_seconds"]), flush=True)
            final_model = learner.server_config["model"]
            final_hash = parameter_hash(final_model)
            final_checkpoint = directory / (prefix + "_final_xT.pt")
            torch.save(dict(seed=seed, variant=variant, phase=phase, round=rounds,
                            setting=run["setting"], parameter_sha256=final_hash,
                            model_state_dict={key: value.detach().cpu().clone()
                                              for key, value in final_model.state_dict().items()},
                            final_metrics=run["metrics"][-1]), str(final_checkpoint))
            history = learner.server_config["x_history"]
            sampled_round = int(np.random.randint(0, len(history)))
            vec_to_params(final_model, history[sampled_round])
            sampled_checkpoint = directory / (prefix + "_sampled_output.pt")
            torch.save(dict(seed=seed, variant=variant, sampled_output_round=sampled_round,
                            model_state_dict={key: value.detach().cpu().clone()
                                              for key, value in final_model.state_dict().items()}),
                       str(sampled_checkpoint))
            synchronize(torch, device)
            run.update(status="complete", final_parameter_sha256=final_hash,
                       final_checkpoint=str(final_checkpoint.relative_to(out)),
                       sampled_output_round=sampled_round,
                       sampled_output_checkpoint=str(sampled_checkpoint.relative_to(out)),
                       timing=dict(initialization_seconds=initialization_time,
                                   training_update_seconds=updates, evaluation_seconds=evaluations,
                                   diagnostic_seconds=diagnostics_time,
                                   total_seconds=time.perf_counter() - started))
            log.write(json.dumps(dict(status="complete", timing=run["timing"],
                                      final_parameter_sha256=final_hash)) + "\n")
        except Exception:
            run.update(status="failed", error=traceback.format_exc())
            log.write(run["error"])
        finally:
            del learner
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return run


def select_shared(candidates, runs, tail):
    rows = []
    for order, candidate in enumerate(candidates):
        group = runs[candidate["id"]]
        eligible = candidate["purpose"] == "shared_gamma_beta_selection"
        complete = all(
            group.get(variant, {}).get("status") == "complete"
            and bool(group[variant].get("metrics"))
            and all(isinstance(item.get("validation_ce"), (int, float))
                    and math.isfinite(item["validation_ce"])
                    for item in group[variant]["metrics"])
            for variant in VARIANT_LABELS
        )
        row = dict(candidate, purpose_eligible=eligible, eligible_for_selection=eligible and complete,
                   all_variants_complete=complete,
                   tie_break_order=order)
        if complete:
            scores = {variant: sum(item["validation_ce"] for item in
                                   group[variant]["metrics"][-tail:]) / min(tail, len(group[variant]["metrics"]))
                      for variant in VARIANT_LABELS}
            row.update(validation_tail_ce_by_variant=scores,
                       mean_validation_tail_ce=sum(scores.values()) / len(scores))
        rows.append(row)
    usable = [row for row in rows if row["eligible_for_selection"] and row["all_variants_complete"]]
    if not usable:
        raise RuntimeError("No complete, finite shared-parameter candidate.")
    winner = min(usable, key=lambda row: (row["mean_validation_tail_ce"], row["tie_break_order"]))
    selected = next(item for item in candidates if item["id"] == winner["id"])
    return dict(selected_setting=selected, criterion="equal-variant mean of last-50-round validation CE",
                tail_rounds=tail, tie_break="candidate list order", candidates=rows)


def save_tables(out, results):
    rows = []
    for phase, groups in (("pilot", results["pilot_runs"]), ("final", results["final_runs"])):
        for group_name, group in groups.items():
            for variant, run in group.items():
                if run.get("status") != "complete":
                    continue
                final = run["metrics"][-1]
                rows.append(dict(phase=phase, group=group_name, seed=run["seed"], variant=variant,
                                 train_objective=final["train_objective"],
                                 accuracy=final.get("test_accuracy", final.get("validation_accuracy")),
                                 exact_zero_fraction=final["exact_zero_fraction"],
                                 near_zero_fraction=final["near_zero_fraction"],
                                 estimator_mse=run["grad_diagnostics"][-1]["estimator_mse"],
                                 compression_relative_error=final["compression_relative_error"],
                                 final_checkpoint=run["final_checkpoint"], **run["timing"]))
    if rows:
        with (out / "per_run_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(args, out):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HOME", str(SOURCE / ".cache" / "huggingface"))
    import numpy as np
    import torch
    from model import Linear
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    result_path = out / "component_pilot_results.json"
    protection_path = out / "protected_original_files.json"
    if protection_path.exists():
        protected = json.loads(protection_path.read_text(encoding="utf-8"))
        verify_protected(protected)
    else:
        protected = protected_files()
        write_json(protection_path, protected)
    features, labels, test_features, test_labels = load_data(args, torch)
    final_indices, pilot_indices, validation, partition_hash, split_hash = prepare_partitions(
        args, out, len(features), np)
    candidates = candidate_settings()
    protocol = dict(experiment="shared_component_pilot_v1", smoke=args.smoke,
                    dataset="MNIST", model="linear", aggregator="CWTM", attack="compressed_increment_IPM",
                    attack_strength=0.1, honest_initialization_all_clients=True,
                    clients=args.clients, attack_num=args.attack_num, batch_size=args.batch_size,
                    training_pool_size=len(features), test_size=len(test_labels),
                    pilot_seed=2026, pilot_rounds=args.pilot_rounds, pilot_candidates=candidates,
                    pilot_budget_rounds_per_variant=len(candidates) * args.pilot_rounds,
                    validation_size=len(validation), validation_seed=2718,
                    selection_rule="minimum equal-variant mean validation CE over final 50 pilot rounds",
                    selection_eligible_purposes=["shared_gamma_beta_selection"],
                    lambda_and_ratio_sensitivity_not_used_for_selection=True,
                    final_seeds=[42, 43, 44, 45, 46], final_rounds=args.final_rounds,
                    final_diagnostic_rounds=diagnostic_rounds(args.final_rounds, args.diagnostic_every),
                    diagnostic_every=args.diagnostic_every, mapping_step=0.01, near_zero_threshold=1e-5,
                    final_partition_sha256=partition_hash, pilot_split_sha256=split_hash,
                    pilot_samples_per_client=[len(row) for row in pilot_indices],
                    final_samples_per_client=[len(row) for row in final_indices],
                    final_refits_validation=True, L1_includes_bias=True,
                    eval_batch_size=args.eval_batch_size, threads=args.threads,
                    data_root=str(args.data_root.resolve()),
                    data_file_sha256={str(path.relative_to(args.data_root)): hash_file(path)
                                      for path in (args.data_root / "MNIST" / "raw").glob("*")
                                      if path.is_file()},
                    gradient_error_definition="mean_honest ||v_i - full_local_CE_gradient_i(x)||^2 / d",
                    tracking_error_definition="mean_honest ||g_i - v_i||^2 / d",
                    compression_error_definition="sum_honest ||c_i-delta_i||^2 / sum_honest ||delta_i||^2",
                    source_sha256=source_fingerprints())
    if result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        if results["protocol"] != protocol:
            raise ValueError("Protocol or sources changed; use another --out directory.")
    else:
        results = dict(status="pilot", protocol=protocol, variants=VARIANT_LABELS,
                       pilot_runs={}, final_runs={}, runtime={})
    results["runtime"] = dict(device=str(device), device_name=torch.cuda.get_device_name(device)
                              if device.type == "cuda" else "CPU", torch=torch.__version__,
                              numpy=np.__version__, python=sys.version)
    write_json(result_path, results)
    pilot_datasets, pilot_local, pilot_objective = make_data(
        pilot_indices, features, labels, args.attack_num, torch, device)
    validation_data = features[validation].to(device), labels[validation].to(device)
    seed_everything(2026, np, torch)
    pilot_model = Linear(input_size=784, output_size=10)
    for candidate_index, candidate in enumerate(candidates):
        group = results["pilot_runs"].setdefault(candidate["id"], {})
        keys = list(VARIANT_LABELS)
        offset = candidate_index % 4
        for variant in keys[offset:] + keys[:offset]:
            previous = group.get(variant, {})
            if previous.get("status") == "complete":
                continue
            setting = dict(candidate, variant=variant)
            group[variant] = run_one(
                args, "pilot", setting, 2026, pilot_model, pilot_datasets, pilot_local,
                pilot_objective, validation_data, args.pilot_rounds, device, out,
                previous.get("attempt", 0) + 1, np, torch)
            write_json(result_path, results)
            save_tables(out, results)
            if (group[variant]["status"] == "failed"
                    and "nonfinite" not in group[variant]["error"].lower().replace("-", "")):
                raise RuntimeError("Pilot implementation/runtime failed; logs preserved: " + group[variant]["error"])
    selection = select_shared(candidates, results["pilot_runs"], min(50, args.pilot_rounds))
    if "selection" in results and results["selection"] != selection:
        raise ValueError("Locked selection differs from pilot records.")
    results["selection"] = selection
    results["status"] = "final"
    write_json(out / "pilot_selection.json", selection)
    write_json(result_path, results)
    print("LOCKED SHARED SETTING: " + json.dumps(selection["selected_setting"]), flush=True)
    if args.pilot_only:
        verify_protected(protected)
        return result_path
    final_datasets, final_local, final_objective = make_data(
        final_indices, features, labels, args.attack_num, torch, device)
    test_data = test_features.to(device), test_labels.to(device)
    for seed_index, seed in enumerate(protocol["final_seeds"]):
        seed_everything(seed, np, torch)
        model = Linear(input_size=784, output_size=10)
        group = results["final_runs"].setdefault(str(seed), {})
        keys = list(VARIANT_LABELS)
        offset = seed_index % 4
        for variant in keys[offset:] + keys[:offset]:
            previous = group.get(variant, {})
            if previous.get("status") == "complete":
                continue
            group[variant] = run_one(
                args, "final", dict(selection["selected_setting"], variant=variant), seed,
                model, final_datasets, final_local, final_objective, test_data,
                args.final_rounds, device, out, previous.get("attempt", 0) + 1, np, torch)
            write_json(result_path, results)
            save_tables(out, results)
            if group[variant]["status"] != "complete":
                raise RuntimeError("Final run failed; raw logs preserved: " + group[variant]["error"])
    verify_protected(protected)
    results["status"] = "complete"
    results["protected_original_files_unchanged"] = True
    write_json(result_path, results)
    save_tables(out, results)
    return result_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data_root", type=Path, default=BASE / "datasets")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--pilot_rounds", type=int, default=300)
    parser.add_argument("--final_rounds", type=int, default=1000)
    parser.add_argument("--diagnostic_every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8192)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot_only", action="store_true")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args(argv)
    args.clients, args.attack_num, args.batch_size = 20, 9, 8
    args.data_ceil, args.test_ceil, args.validation_size = 60000, 10000, 2000
    if args.smoke:
        args.clients, args.attack_num = 4, 1
        args.data_ceil, args.test_ceil, args.validation_size = 256, 128, 32
        args.pilot_rounds, args.final_rounds = 3, 3
        args.diagnostic_every, args.log_every = 1, 3
    for key in ("pilot_rounds", "final_rounds", "diagnostic_every", "threads", "eval_batch_size", "log_every"):
        if getattr(args, key) < 1:
            parser.error(key + " must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = (args.out or BASE / "runs_component_pilot" /
           ("smoke" if args.smoke else "mnist_linear_cwtm_ipm")).resolve()
    if out == OLD_RESULTS.resolve() or OLD_RESULTS.resolve() in out.parents:
        raise ValueError("New experiments must not write inside existing result directories.")
    out.mkdir(parents=True, exist_ok=True)
    path = run(args, out)
    print("Results: " + str(path), flush=True)
    if not args.no_plot and not args.pilot_only:
        subprocess.run([sys.executable, str(SOURCE / "plot_component_pilot.py"),
                        "--input", str(path)], check=True)
    return path


if __name__ == "__main__":
    main()

"""Twenty new paired runs on the original nonconvex L1-regularized MNIST CNN.

Full MPROX; original-SGDM Polyak estimator; L1 subgradient instead of prox;
and direct Top-k(STORM) messages instead of EF21. No tuning or old-result edits.
"""

import argparse
import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from train_component_ablation import evaluate_metrics, make_variant_config, parameter_hash, seed_everything, synchronize
from train_component_pilot import make_data, diagnostic_rounds
from train_component_original_main import hash_file, verify_hashes
from train_component_sgdm_polyak import source_hashes as previous_source_hashes
from train_momentum_ablation import get_partition, write_json


SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
NEW_ROOT = BASE / "runs_cnn_component_ablation"
VARIANTS = {
    "full": "Full MPROX",
    "polyak": "Polyak (original SGDM beta=0.1)",
    "subgradient": "L1 subgradient",
    "no_ef21": "No EF21: direct Top-k(STORM)",
}
NEW_FILES = {
    "train_cnn_component_ablation.py", "plot_cnn_component_ablation.py",
    "write_cnn_component_ablation_notes.py", "verify_cnn_component_ablation.py",
    "framework/federated/noef21_ablation.py", "tests/test_noef21_ablation.py",
    "tests/test_cnn_component_protocol.py",
}


def source_hashes():
    values = previous_source_hashes()
    for name in ("train_cnn_component_ablation.py", "framework/federated/noef21_ablation.py",
                 "model/cnn.py", "datasets/mnist.py", "framework/federated/base.py", "config.py"):
        values[str((SOURCE / name).resolve())] = hash_file(SOURCE / name)
    return values


def protected_files():
    files = [p for p in SOURCE.rglob("*") if p.is_file()
             and p.suffix in (".py", ".json", ".tex", ".ipynb")
             and "__pycache__" not in p.parts and ".cache" not in p.parts
             and p.relative_to(SOURCE).as_posix() not in NEW_FILES]
    for directory in BASE.iterdir():
        if directory.is_dir() and directory.name not in (
                "datasets", "py39_env", SOURCE.name, ".idea", NEW_ROOT.name):
            files.extend(p for p in directory.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts)
    return {str(p.resolve()): hash_file(p) for p in sorted(set(files))}


def load_cnn_data(args, torch):
    from torchvision import transforms
    from torchvision.datasets import MNIST
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    train = MNIST(str(args.data_root), train=True, download=False, transform=transform)
    test = MNIST(str(args.data_root), train=False, download=False, transform=transform)
    # Cache the exact original PIL Resize -> ToTensor transformation once.
    x = torch.stack([train[i][0] for i in range(args.data_ceil)])
    y = train.targets[:args.data_ceil].clone()
    tx = torch.stack([test[i][0] for i in range(args.test_ceil)])
    ty = test.targets[:args.test_ceil].clone()
    return x, y, tx, ty


def learner_class(variant):
    from framework.federated.instrumented_component_ablation import InstrumentedComponentAblation
    from framework.federated.sgdm_polyak_ablation import OriginalSGDMPolyakAblation
    from framework.federated.noef21_ablation import NoEF21Ablation
    if variant == "no_ef21":
        return NoEF21Ablation
    if variant == "polyak":
        return OriginalSGDMPolyakAblation
    return InstrumentedComponentAblation


def compression_fields(aggregate):
    residual = aggregate.get("ef21_tracking_mse_per_coordinate_mean")
    return dict(
        compression_relative_error=aggregate.get("compression_error_ratio_micro"),
        compression_delta_sq_sum=aggregate.get("delta_squared_norm_sum"),
        compression_error_sq_sum=aggregate.get("compression_error_squared_norm_sum"),
        tracking_mse=residual, message_residual_mse=residual,
        storm_vs_polyak_delta_norm=aggregate.get("storm_vs_polyak_delta_norm_mean"),
        gradient_drift_norm=aggregate.get("gradient_drift_norm_mean"),
    )


def run_one(args, variant, seed, initial_model, datasets, local_data, objective,
            evaluation, out, attempt, device, np, torch):
    from component_pilot_metrics import parameter_sparsity, measure_gradient_diagnostics
    from framework.federated.ByzEF21MProx import vec_to_params
    directory = out / "logs" / ("seed_{}".format(seed)) / variant
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "attempt_{:03d}".format(attempt)
    suffixes = dict(csv_log=".csv", text_log=".log", round_log="_rounds.csv",
                    compression_client_log="_compression_clients.csv",
                    gradient_log="_gradient_diagnostics.jsonl")
    paths = {key: directory / (prefix + suffix) for key, suffix in suffixes.items()}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Attempt artifacts already exist; no log may be overwritten")
    config = make_variant_config(args, variant, seed)
    run = dict(status="running", origin="new_training", phase="final", seed=seed, variant=variant,
               attempt=attempt, setting=copy.deepcopy(args.shared_setting), metrics=[], grad_diagnostics=[],
               initialization_sha256=parameter_hash(initial_model),
               gradient_evaluations_per_client_update=1 if variant == "polyak" else 2,
               **{key: str(path.relative_to(out)) for key, path in paths.items()})
    seed_everything(seed, np, torch)
    synchronize(torch, device)
    started = time.perf_counter()
    updates = evaluations = diagnostics = 0.0
    learner = None
    with paths["csv_log"].open("x", newline="", encoding="utf-8") as raw, \
            paths["text_log"].open("x", encoding="utf-8") as log, \
            paths["round_log"].open("x", newline="", encoding="utf-8") as round_stream, \
            paths["compression_client_log"].open("x", newline="", encoding="utf-8") as compression, \
            paths["gradient_log"].open("x", encoding="utf-8") as gradient:
        metric_writer = round_writer = compression_writer = None
        log.write(json.dumps(dict(seed=seed, phase="final", config=config, rounds=args.final_rounds,
                                  model="cnn", momentum_convention="original_sgdm_history_beta"
                                  if variant == "polyak" else "storm", ef21_enabled=variant != "no_ef21")) + "\n")
        try:
            learner = learner_class(variant)(
                epoch_num=args.final_rounds, client_num=args.clients, client_dataset_list=datasets,
                test_dataset=torch.utils.data.TensorDataset(*[item.cpu() for item in evaluation]),
                model=copy.deepcopy(initial_model), device=device, config=config)
            synchronize(torch, device)
            initialization_time = time.perf_counter() - started
            run["compressor"] = learner.compressor_metadata
            run["ef21_enabled"] = variant != "no_ef21"
            if variant == "polyak":
                run["momentum_convention"] = dict(beta=0.1, retained_momentum_weight=0.1,
                                                  fresh_gradient_weight=0.9,
                                                  formula="v_new = beta * v_old + (1 - beta) * grad_next")
            if variant == "no_ef21":
                from framework.federated.noef21_ablation import NO_EF21_PROTOCOL
                run["communication_protocol"] = NO_EF21_PROTOCOL
            diagnostic_schedule = diagnostic_rounds(args.final_rounds, args.diagnostic_every)
            evaluation_schedule = diagnostic_rounds(args.final_rounds, args.evaluate_every)
            for index in range(args.final_rounds + 1):
                update_time = evaluation_time = diagnostic_time = 0.0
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
                if index in evaluation_schedule:
                    synchronize(torch, device)
                    tick = time.perf_counter()
                    measured = evaluate_metrics(learner.server_config["model"], objective, evaluation,
                                                args.prox_lam, args.eval_batch_size, torch)
                    measured.update(parameter_sparsity(learner.server_config["model"], torch,
                                                       near_zero_threshold=1e-5))
                    synchronize(torch, device)
                    evaluation_time = time.perf_counter() - tick
                    evaluations += evaluation_time
                if index in diagnostic_schedule:
                    synchronize(torch, device)
                    tick = time.perf_counter()
                    diagnosed = measure_gradient_diagnostics(learner, local_data, args.prox_lam, torch,
                                                             batch_size=args.eval_batch_size, mapping_step=0.01)
                    synchronize(torch, device)
                    diagnostic_time = time.perf_counter() - tick
                    diagnostics += diagnostic_time
                    diagnosed = dict(round=index, message_residual_mse=diagnosed["tracking_mse"], **diagnosed)
                    run["grad_diagnostics"].append(diagnosed)
                    gradient.write(json.dumps(diagnosed, allow_nan=False) + "\n")
                    gradient.flush()
                common = dict(round=index, update_seconds=update_time,
                              evaluation_seconds=evaluation_time, diagnostic_seconds=diagnostic_time,
                              elapsed_seconds=time.perf_counter() - started, **compression_fields(aggregate))
                if index:
                    if round_writer is None:
                        round_writer = csv.DictWriter(round_stream, fieldnames=list(common))
                        round_writer.writeheader()
                    round_writer.writerow(common)
                    round_stream.flush()
                if index in evaluation_schedule:
                    record = dict(measured, **common)
                    if any(isinstance(value, float) and not math.isfinite(value) for value in record.values()):
                        raise RuntimeError("Nonfinite evaluation or diagnostic")
                    if metric_writer is None:
                        metric_writer = csv.DictWriter(raw, fieldnames=list(record))
                        metric_writer.writeheader()
                    metric_writer.writerow(record)
                    raw.flush()
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    run["metrics"].append(record)
                    if index % args.log_every == 0 or index == args.final_rounds:
                        print("CNN seed={} {:12s} {}/{} J={:.6f} acc={:.4f} elapsed={:.1f}s".format(
                            seed, variant, index, args.final_rounds, record["train_objective"],
                            record["test_accuracy"], record["elapsed_seconds"]), flush=True)
            model = learner.server_config["model"]
            final_hash = parameter_hash(model)
            final_checkpoint = directory / (prefix + "_final_xT.pt")
            torch.save(dict(seed=seed, variant=variant, phase="final", round=args.final_rounds,
                            setting=run["setting"], parameter_sha256=final_hash,
                            model_state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                            final_metrics=run["metrics"][-1]), str(final_checkpoint))
            history = learner.server_config["x_history"]
            sampled_round = int(np.random.randint(0, len(history)))
            vec_to_params(model, history[sampled_round])
            sampled_checkpoint = directory / (prefix + "_sampled_output.pt")
            torch.save(dict(seed=seed, variant=variant, sampled_output_round=sampled_round,
                            model_state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()}),
                       str(sampled_checkpoint))
            synchronize(torch, device)
            run.update(status="complete", final_parameter_sha256=final_hash,
                       final_checkpoint=str(final_checkpoint.relative_to(out)), sampled_output_round=sampled_round,
                       sampled_output_checkpoint=str(sampled_checkpoint.relative_to(out)),
                       timing=dict(initialization_seconds=initialization_time, training_update_seconds=updates,
                                   evaluation_seconds=evaluations, diagnostic_seconds=diagnostics,
                                   total_seconds=time.perf_counter() - started),
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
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


def run(args, out):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HOME", str(SOURCE / ".cache" / "huggingface"))
    import numpy as np
    import torch
    import torchvision
    from model import CNN
    from train_comparison import make_config
    from framework.federated.noef21_ablation import NO_EF21_PROTOCOL
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    original = make_config("Byz-EF21-MPROX", "CWTM", "IPM", args.batch_size, args.attack_num)
    args.shared_setting = dict(id="original_main", purpose="fixed_original_main_no_tuning",
                               **{key: original[key] for key in ("gamma", "beta", "prox_lam", "compress_ratio")})
    for key in ("gamma", "beta", "prox_lam", "compress_ratio"):
        setattr(args, key, original[key])
    result_path = out / "cnn_component_results.json"
    existing = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    protected, frozen = ((existing["protected_files"], existing["source_hashes"])
                         if existing else (protected_files(), source_hashes()))
    if existing:
        verify_hashes(protected)
        verify_hashes(frozen)
    features, labels, tx, ty = load_cnn_data(args, torch)
    indices, partition_hash = get_partition(out / "client_partition.json", len(features), args.clients, 42, np)
    reference_path = BASE / "runs" / "exp8" / "experiment_results.json"
    reference_config = json.loads(reference_path.read_text(encoding="utf-8"))["config"]
    if not args.smoke:
        for old, value in (("model", "cnn"), ("epochs", args.final_rounds), ("clients", args.clients),
                           ("attack_num", args.attack_num), ("batch_size", args.batch_size),
                           ("data_ceil", args.data_ceil), ("test_ceil", args.test_ceil)):
            if reference_config[old] != value:
                raise ValueError("Historical CNN task configuration differs: " + old)
    protocol = dict(
        experiment="nonconvex_cnn_component_ablation_v1", smoke=args.smoke, dataset="MNIST", model="cnn",
        objective_class="nonconvex_composite_cross_entropy_plus_L1", model_dimension=268362,
        input_shape=[1, 32, 32], preprocessing="PIL Resize((32,32)) then ToTensor; no augmentation",
        clients=args.clients, attack_num=args.attack_num, batch_size=args.batch_size,
        training_pool_size=len(features), test_size=len(ty), aggregator="CWTM", attack="compressed_message_IPM",
        attack_strength=0.1, attack_semantics={v: "TopK(STORM estimate)" if v == "no_ef21" else "compressed EF21 increment" for v in VARIANTS},
        original_main_config=original, shared_setting=args.shared_setting, tune_budget=0, tuning_budget_per_variant=0,
        momentum_convention="original_sgdm_history_beta", momentum_formula="v_new = beta * v_old + (1 - beta) * grad_next",
        polyak_history_weight=0.1, polyak_fresh_gradient_weight=0.9, no_ef21_protocol=NO_EF21_PROTOCOL,
        final_seeds=[42,43,44,45,46], final_rounds=args.final_rounds,
        evaluate_every=args.evaluate_every, evaluation_rounds=diagnostic_rounds(args.final_rounds,args.evaluate_every),
        diagnostic_every=args.diagnostic_every, final_diagnostic_rounds=diagnostic_rounds(args.final_rounds,args.diagnostic_every),
        partition_file="client_partition.json", partition_seed=42, final_partition_sha256=partition_hash,
        final_samples_per_client=list(map(len,indices)), L1_includes_bias=True,
        honest_initialization_all_clients=True, mapping_step=0.01, near_zero_threshold=1e-5,
        eval_batch_size=args.eval_batch_size, threads=8, reference_task_file=str(reference_path),
        reference_task_config=reference_config, data_root=str(args.data_root.resolve()),
        data_file_sha256={str(path.relative_to(args.data_root)): hash_file(path)
                          for path in sorted((args.data_root/'MNIST'/'raw').glob('*')) if path.is_file()},
        gradient_error_definition="mean_honest ||v_i-full_local_CE_gradient_i(x)||^2/d, excluding L1",
        message_residual_definition="mean_honest ||local_compressed_estimate_i-v_i||^2/d; EF21 tracking where enabled, direct compression residual without EF21",
        source_sha256={str(Path(name).relative_to(SOURCE)):value for name,value in frozen.items()},
    )
    if existing and existing["protocol"] != protocol:
        raise ValueError("Immutable protocol differs; use a fresh experiment directory")
    if existing and existing["status"] == "complete":
        return result_path
    results = existing or dict(status="running",protocol=protocol,variants=VARIANTS,final_runs={},
                               protected_files=protected,source_hashes=frozen,created_unix=time.time())
    results["runtime"] = dict(device=str(device), device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                              python=sys.version, numpy=np.__version__, torch=torch.__version__,torchvision=torchvision.__version__)
    write_json(result_path,results)
    write_json(out/'protected_original_files.json',protected)
    datasets, local, objective = make_data(indices,features,labels,args.attack_num,torch,device)
    evaluation = tx.to(device),ty.to(device)
    for seed_index,seed in enumerate(protocol["final_seeds"]):
        seed_everything(seed,np,torch)
        model=CNN(in_channels=1,num_classes=10)
        group=results["final_runs"].setdefault(str(seed),{})
        keys=list(VARIANTS); offset=seed_index%4
        for variant in keys[offset:]+keys[:offset]:
            previous=group.get(variant,{})
            if previous.get('status')=='complete':
                continue
            if device.type=='cuda':
                torch.cuda.reset_peak_memory_stats(device)
            group[variant]=run_one(args,variant,seed,model,datasets,local,objective,evaluation,
                                   out,previous.get('attempt',0)+1,device,np,torch)
            write_json(result_path,results)
            if group[variant]['status']!='complete':
                raise RuntimeError('CNN run failed; raw logs retained: '+group[variant]['error'])
    verify_hashes(protected); verify_hashes(frozen)
    results.update(status='complete',protected_original_files_unchanged=True,completed_unix=time.time(),
                   new_training_run_count=20,verified_reused_run_count=0)
    write_json(result_path,results)
    return result_path


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--no_plot',action='store_true')
    args=parser.parse_args(argv)
    args.clients,args.attack_num,args.batch_size=20,9,10
    args.data_ceil,args.test_ceil,args.final_rounds=10000,1000,1000
    args.evaluate_every,args.diagnostic_every,args.log_every=10,100,100
    args.eval_batch_size,args.data_root=256,BASE/'datasets'
    if args.smoke:
        args.clients,args.attack_num,args.data_ceil,args.test_ceil=4,1,256,128
        args.final_rounds,args.evaluate_every,args.diagnostic_every,args.log_every=3,1,1,3
    return args


def main(argv=None):
    args=parse_args(argv)
    out=(args.out or NEW_ROOT/('smoke' if args.smoke else 'mnist_cnn_cwtm_ipm')).resolve()
    if NEW_ROOT.resolve() not in out.parents:
        raise ValueError('--out must be a fresh subdirectory of '+str(NEW_ROOT))
    if out.exists() and any(out.iterdir()) and not (out/'cnn_component_results.json').exists():
        raise ValueError('Nonempty output lacks experiment manifest; use a fresh directory')
    out.mkdir(parents=True,exist_ok=True)
    path=run(args,out)
    print('Results: '+str(path),flush=True)
    if not args.no_plot and not (out/'cnn_component_ablation_performance.pdf').exists():
        subprocess.run([sys.executable,str(SOURCE/'plot_cnn_component_ablation.py'),'--input',str(path)],check=True)
    return path


if __name__=='__main__':
    main()

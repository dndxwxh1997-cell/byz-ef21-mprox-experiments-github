"""Extend the fixed CNN ablation to RFA/CWTM and SF/IPM/LF/ALIE.

The verified CWTM/IPM group is read-only and reused.  Seven new groups retain
all four variants, five paired seeds, saved data allocation and hyperparameters.
LF deliberately preserves the original message-proxy implementation; see the
explicit attack definition in every manifest.  No tuning is performed.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import train_cnn_component_ablation as cnn
from train_component_original_main import hash_file, verify_hashes
from train_momentum_ablation import digest, write_json


SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
NEW_ROOT = BASE / "runs_cnn_ablation_grid"
SCHEMA = "cnn_ablation_grid_v1"
EXPERIMENT = "nonconvex_cnn_ablation_grid_group_v1"
SEEDS = (42, 43, 44, 45, 46)
ATTACK_MAP = {"SF": "sign_flip", "IPM": "ipm", "LF": "label_flip", "ALIE": "alie"}
# Queue label-flip proxy groups last, without changing their definition.
NEW_GROUPS = (("CWTM", "SF"), ("CWTM", "ALIE"), ("RFA", "SF"),
              ("RFA", "IPM"), ("RFA", "ALIE"), ("CWTM", "LF"), ("RFA", "LF"))
ARTIFACT_KEYS = ("csv_log", "text_log", "round_log", "compression_client_log",
                 "gradient_log", "final_checkpoint", "sampled_output_checkpoint")
ORIGINAL_VARIANT_CONFIG = cnn.make_variant_config
ALIE_Z = 1.335388348483105


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def group_id(aggregator, attack):
    return "{}_{}".format(aggregator, attack).lower()


def reference_path(smoke):
    return BASE / "runs_cnn_component_ablation" / (
        "smoke" if smoke else "mnist_cnn_cwtm_ipm") / "cnn_component_results.json"


def verify_reference(smoke):
    """Check the old verified result and every raw artifact before reuse."""
    path = reference_path(smoke).resolve()
    data = read_json(path)
    report_path = path.parent / "validation_report.json"
    report = read_json(report_path)
    result_sha = hash_file(path)
    p = data["protocol"]
    if (data.get("status") != "complete" or p.get("smoke") != smoke
            or p.get("experiment") != "nonconvex_cnn_component_ablation_v1"
            or p.get("aggregator") != "CWTM" or p.get("attack") != "compressed_message_IPM"
            or p.get("final_seeds") != list(SEEDS)
            or report.get("status") != "passed" or report.get("failure_count") != 0
            or report.get("input_sha256") != result_sha):
        raise ValueError("Reference must be the completed verified paired CNN CWTM/IPM experiment")
    verify_hashes(data["source_hashes"])
    bundle_path = path.parent / "bundle_manifest.json"
    bundle = read_json(bundle_path) if bundle_path.exists() else None
    if not smoke and (not bundle or bundle.get("result_sha256") != result_sha
                      or bundle.get("validation_report_sha256") != hash_file(report_path)):
        raise ValueError("Formal reference bundle provenance does not match")
    artifact_hashes = {}
    for seed in SEEDS:
        runs = data["final_runs"][str(seed)]
        if (set(runs) != set(cnn.VARIANTS)
                or len({run["initialization_sha256"] for run in runs.values()}) != 1):
            raise ValueError("Reference variants or paired initialization differ")
        for variant, run in runs.items():
            if (run.get("status") != "complete" or run.get("seed") != seed
                    or run.get("variant") != variant):
                raise ValueError("Incomplete reference run")
            for key in ARTIFACT_KEYS:
                relative = run[key]
                artifact = (path.parent / relative).resolve()
                if path.parent not in artifact.parents or not artifact.is_file():
                    raise ValueError("Missing or unsafe reference artifact: " + relative)
                value = hash_file(artifact)
                if bundle and bundle.get("files", {}).get(Path(relative).as_posix(), {}).get("sha256") != value:
                    raise ValueError("Reference artifact differs from verified bundle: " + relative)
                artifact_hashes[relative] = value
    if len(artifact_hashes) != 140:
        raise ValueError("Expected exactly seven artifacts for each of twenty reference runs")
    partition_path = path.parent / p["partition_file"]
    if digest(read_json(partition_path)) != p["final_partition_sha256"]:
        raise ValueError("Reference client allocation digest differs")
    evidence = dict(result_file=str(path), result_sha256=result_sha,
                    validation_report_file=str(report_path), validation_report_sha256=hash_file(report_path),
                    artifact_sha256=artifact_hashes, artifact_count=len(artifact_hashes),
                    partition_file=str(partition_path), partition_file_sha256=hash_file(partition_path))
    if bundle:
        evidence.update(bundle_manifest_file=str(bundle_path), bundle_manifest_sha256=hash_file(bundle_path))
    return path, data, evidence


def grid_source_hashes(reference):
    frozen = dict(reference["source_hashes"])
    for relative in ("train_cnn_ablation_grid.py", "framework/federated/grid_runtime.py"):
        frozen[str((SOURCE / relative).resolve())] = hash_file(SOURCE / relative)
    if len(frozen) != 22:
        raise ValueError("The expected twenty original algorithm sources plus two grid sources are required")
    verify_hashes(frozen)
    return frozen


def is_new_grid_source(path):
    relative = path.relative_to(SOURCE).as_posix()
    return (relative == "framework/federated/grid_runtime.py"
            or "cnn_ablation_grid" in path.name or "cnn_grid" in path.name)


def protected_files():
    paths = [path for path in SOURCE.rglob("*")
             if path.is_file() and path.suffix in (".py", ".json", ".tex", ".ipynb")
             and "__pycache__" not in path.parts and ".cache" not in path.parts
             and not is_new_grid_source(path)]
    for directory in BASE.iterdir():
        if directory.is_dir() and directory.name not in (
                "datasets", "py39_env", SOURCE.name, ".idea", NEW_ROOT.name):
            paths.extend(path for path in directory.rglob("*")
                         if path.is_file() and "__pycache__" not in path.parts)
    return {str(path.resolve()): hash_file(path) for path in sorted(set(paths))}


def aggregation_definition(aggregator):
    if aggregator == "RFA":
        return dict(name="RFA", function="train_comparison.geometric_median_torch",
                    input_weights="equal", initialization="arithmetic mean of received server estimates",
                    distance_floor_nu=1e-10, maximum_iterations=100,
                    stopping_criterion="absolute L2 norm of next minus current iterate < 1e-7",
                    tolerance=1e-7, return_on_stop="previous iterate, matching original code",
                    approximation_certificate=None)
    return dict(name="CWTM", function="train_comparison.coordinate_wise_trimmed_mean_torch",
                trim_each_tail="assumed_byz=f", retained_count="n-2*f", input_weights="equal")


def attack_definition(attack, clients=20, attack_num=9):
    if attack == "SF":
        return dict(name="SF", implementation="original_message_sign_flip", strength=1.0,
                    formula="message_i = -own_uploaded_message_i")
    if attack == "IPM":
        return dict(name="IPM", implementation="original_message_ipm", strength=0.1,
                    formula="message_i = -0.1 * mean_honest_uploaded_messages")
    if attack == "LF":
        return dict(name="LF", implementation="original_message_proxy", strength=1.0,
                    formula="message_i = -mean_honest_uploaded_messages",
                    labels_are_modified=False,
                    limitation="Original LF is a message proxy; it does not actually flip training labels")
    from train_comparison import _approx_inv_norm
    honest = clients - attack_num
    ratio = min(max((honest - 1) / max(1, honest), 0.5), 0.999)
    z = _approx_inv_norm(ratio)
    return dict(name="ALIE", implementation="original_message_alie", strength=z,
                formula="message_i = honest_mean + z * honest_sample_standard_deviation",
                standard_deviation="torch.std default unbiased=True", normal_quantile_probability=ratio,
                quantile_implementation="train_comparison._approx_inv_norm")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3, help="Independent worker processes; default 3")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, help="New grid output inside runs_cnn_ablation_grid")
    parser.add_argument("--worker-group", choices=[group_id(*item) for item in NEW_GROUPS],
                        help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help="Three-round implementation check only")
    parser.add_argument("--no-postprocess", action="store_true", help="Leave verification and plotting to separate commands")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out = (args.out or (NEW_ROOT / "smoke" if args.smoke else NEW_ROOT)).resolve()
    if args.out != NEW_ROOT.resolve() and NEW_ROOT.resolve() not in args.out.parents:
        parser.error("--out must be runs_cnn_ablation_grid or a child directory")
    return args


def configure_training(args, reference):
    shared = cnn.parse_args(["--smoke"] if args.smoke else [])
    shared.device = args.device
    p = reference["protocol"]
    shared.shared_setting = copy.deepcopy(p["shared_setting"])
    for key in ("gamma", "beta", "prox_lam", "compress_ratio"):
        setattr(shared, key, p["shared_setting"][key])
    expected = dict(clients="clients", attack_num="attack_num", batch_size="batch_size",
                    data_ceil="training_pool_size", test_ceil="test_size", final_rounds="final_rounds",
                    evaluate_every="evaluate_every", diagnostic_every="diagnostic_every",
                    eval_batch_size="eval_batch_size")
    for arg_name, protocol_name in expected.items():
        if getattr(shared, arg_name) != p[protocol_name]:
            raise ValueError("Shared CNN setting differs from reference: " + arg_name)
    return shared


def group_protocol(reference, aggregator, attack, frozen, args):
    p = copy.deepcopy(reference["protocol"])
    original = copy.deepcopy(p["original_main_config"])
    original.update(robust_agg=aggregator.lower(), attack_type=ATTACK_MAP[attack])
    for key, value in p["original_main_config"].items():
        if key not in ("robust_agg", "attack_type") and original[key] != value:
            raise AssertionError("Non-aggregation/attack parameter changed")
    attack_info = attack_definition(attack, p["clients"], p["attack_num"])
    p.update(experiment=EXPERIMENT, aggregator=aggregator, attack="compressed_message_" + attack,
             attack_name=attack, attack_strength=attack_info["strength"], original_main_config=original,
             aggregation_implementation=aggregation_definition(aggregator), attack_definition=attack_info,
             history_storage="cpu_lossless", history_cpu=True,
             history_definition="Exact detached CPU copies of all iterates; training states stay on the training device",
             concurrency=dict(independent_processes=args.jobs, threads_per_process=p["threads"],
                              shared_gpu_if_cuda=True, effect="runtime only; paired deterministic streams unchanged"),
             source_sha256={str(Path(path).relative_to(SOURCE)): value for path, value in frozen.items()},
             reference_cwtm_ipm_result=str(reference_path(args.smoke).resolve()),
             evaluation_points_are_observed=True, curve_interpolation=False)
    return p


def initialize_grid(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "grid_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (manifest.get("schema") != SCHEMA or manifest["protocol"]["smoke"] != args.smoke
                or manifest["protocol"]["jobs"] != args.jobs or manifest["protocol"]["requested_device"] != args.device):
            raise ValueError("Existing grid immutable runtime/protocol differs")
        verify_hashes(manifest["source_hashes"])
        verify_hashes(read_json(manifest["protected_files_file"]))
        _, _, evidence = verify_reference(args.smoke)
        if evidence != manifest["verified_reference"]:
            raise ValueError("Previously verified reference changed")
        return manifest_path, manifest
    if any(out.iterdir()):
        raise ValueError("Nonempty output lacks a grid manifest; choose a fresh directory")
    reference_file, reference, evidence = verify_reference(args.smoke)
    shared = configure_training(args, reference)
    frozen = grid_source_hashes(reference)
    protected = protected_files()
    protected_path = out / "protected_original_files.json"
    write_json(protected_path, protected)
    protocol = copy.deepcopy(reference["protocol"])
    protocol.update(experiment=SCHEMA, aggregators=["RFA", "CWTM"], attacks=["SF", "IPM", "LF", "ALIE"],
                    variants=copy.deepcopy(cnn.VARIANTS), jobs=args.jobs, requested_device=args.device,
                    new_groups=7, total_groups=8, expected_total_runs=160, expected_new_training_runs=140,
                    expected_verified_reused_runs=20, history_storage_new_groups="cpu_lossless",
                    reference_result_file=str(reference_file), reference_result_sha256=evidence["result_sha256"],
                    source_sha256={str(Path(path).relative_to(SOURCE)):value for path,value in frozen.items()},
                    label_flip_definition="original_message_proxy; labels are unchanged",
                    no_hyperparameter_tuning=True)
    reused = dict(id="cwtm_ipm", aggregator="CWTM", attack="IPM", result_file=str(reference_file),
                  origin="reused_verified", result_sha256=evidence["result_sha256"], status="complete",
                  reused_run_count=20)
    groups = [dict(id=group_id(agg, atk), aggregator=agg, attack=atk,
                   result_file=str((out/group_id(agg,atk)/"cnn_component_results.json").resolve()),
                   origin="new_training", status="pending") for agg, atk in NEW_GROUPS]
    groups.append(reused)
    manifest = dict(schema=SCHEMA, status="running", protocol=protocol, groups=groups,
                    created_unix=time.time(), source_hashes=frozen, protected_files_file=str(protected_path),
                    protected_files=protected,
                    verified_reference=evidence, new_training_run_count=0, verified_reused_run_count=20)
    write_json(manifest_path, manifest)
    # Pre-create every immutable group manifest before starting worker processes.
    # A single worker remains the only writer for each group thereafter.
    for group in groups:
        if group["origin"] == "reused_verified":
            continue
        result_file = Path(group["result_file"])
        result_file.parent.mkdir(parents=True, exist_ok=True)
        partition_file = result_file.parent / "client_partition.json"
        with Path(evidence["partition_file"]).open("rb") as stream, partition_file.open("xb") as destination:
            destination.write(stream.read())
        if hash_file(partition_file) != evidence["partition_file_sha256"]:
            raise RuntimeError("Copied original partition bytes differ")
        payload = dict(status="pending", protocol=group_protocol(reference,group["aggregator"],group["attack"],frozen,args),
                       variants=copy.deepcopy(cnn.VARIANTS), final_runs={}, source_hashes=frozen,
                       protected_files=protected, protected_files_file=str(protected_path),
                       grid_manifest_file=str(manifest_path), group_id=group["id"], origin="new_training",
                       created_unix=time.time(), reference_result_file=str(reference_file),
                       reference_result_sha256=evidence["result_sha256"])
        write_json(result_file, payload)
    return manifest_path, manifest


def run_worker(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HOME", str(SOURCE / ".cache" / "huggingface"))
    import numpy as np
    import torch
    import torchvision
    from model import CNN
    from framework.federated.grid_runtime import cpu_history_learner_class
    manifest_path = args.out / "grid_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema") != SCHEMA or manifest["protocol"]["smoke"] != args.smoke:
        raise ValueError("Worker requires the matching initialized grid")
    group = next(item for item in manifest["groups"] if item["id"] == args.worker_group)
    if group["origin"] != "new_training":
        raise ValueError("A reused reference can never be trained")
    result_file = Path(group["result_file"])
    results = read_json(result_file)
    verify_hashes(results["source_hashes"])
    reference = read_json(reference_path(args.smoke))
    if hash_file(reference_path(args.smoke)) != results["reference_result_sha256"]:
        raise ValueError("Reference result changed")
    shared = configure_training(args, reference)
    torch.set_num_threads(results["protocol"]["threads"])
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def variant_config(config_args, variant, seed):
        original = ORIGINAL_VARIANT_CONFIG(config_args, variant, seed)
        changed = dict(original, robust_agg=group["aggregator"].lower(), attack_type=ATTACK_MAP[group["attack"]])
        assert {key:value for key,value in original.items() if key not in ("robust_agg","attack_type")} == {
            key:value for key,value in changed.items() if key not in ("robust_agg","attack_type")}
        return changed

    previous_config, previous_class = cnn.make_variant_config, cnn.learner_class
    cnn.make_variant_config, cnn.learner_class = variant_config, cpu_history_learner_class
    try:
        if results["status"] == "complete":
            print("Already complete: " + group["id"], flush=True)
            return
        results.update(status="running", runtime=dict(device=str(device),
                       device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                       python=sys.version, numpy=np.__version__, torch=torch.__version__,torchvision=torchvision.__version__,
                       process_id=os.getpid(), jobs=args.jobs, threads=torch.get_num_threads(),
                       history_storage="cpu_lossless", history_cpu=True))
        results.pop("error",None)
        write_json(result_file,results)
        features,labels,tx,ty=cnn.load_cnn_data(shared,torch)
        saved_partition=read_json(result_file.parent/"client_partition.json")
        if digest(saved_partition)!=results["protocol"]["final_partition_sha256"]:
            raise ValueError("Saved original data allocation differs")
        indices=saved_partition["client_indices"]
        if len(indices)!=shared.clients or max(max(row) for row in indices)>=len(features):
            raise ValueError("Partition does not match the unchanged data pool")
        datasets,local,objective=cnn.make_data(indices,features,labels,shared.attack_num,torch,device)
        evaluation=tx.to(device),ty.to(device)
        for seed_index,seed in enumerate(SEEDS):
            cnn.seed_everything(seed,np,torch)
            model=CNN(in_channels=1,num_classes=10)
            runs=results["final_runs"].setdefault(str(seed),{})
            keys=list(cnn.VARIANTS);offset=seed_index%len(keys)
            for variant in keys[offset:]+keys[:offset]:
                previous=runs.get(variant,{})
                if previous.get("status")=="complete":
                    continue
                attempt=previous.get("attempt",0)+1
                prior=list(previous.get("prior_attempts",[]))
                if previous:
                    prior.append({key:value for key,value in previous.items() if key!="prior_attempts"})
                running=dict(status="running",origin="new_training",phase="final",seed=seed,variant=variant,
                             attempt=attempt,initialization_sha256=cnn.parameter_hash(model),prior_attempts=prior,
                             started_unix=time.time())
                runs[variant]=running
                write_json(result_file,results)
                if device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                print("GRID {} seed={} variant={} attempt={}".format(group["id"],seed,variant,attempt),flush=True)
                trained=cnn.run_one(shared,variant,seed,model,datasets,local,objective,evaluation,
                                    result_file.parent,attempt,device,np,torch)
                trained["prior_attempts"]=prior
                runs[variant]=trained
                write_json(result_file,results)
                if trained.get("status")!="complete":
                    raise RuntimeError("Training failed; no parameters or seeds changed: "+trained.get("error","unknown"))
        verify_hashes(results["source_hashes"])
        verify_hashes(results["protected_files"])
        results.update(status="complete",completed_unix=time.time(),new_training_run_count=20,
                       verified_reused_run_count=0,protected_original_files_unchanged=True)
        write_json(result_file,results)
        print("COMPLETE "+group["id"],flush=True)
    except Exception:
        results.update(status="failed",error=traceback.format_exc(),failed_unix=time.time())
        write_json(result_file,results)
        raise
    finally:
        cnn.make_variant_config,cnn.learner_class=previous_config,previous_class


def refresh_group(group):
    if group["origin"]=="reused_verified":
        if hash_file(group["result_file"])!=group["result_sha256"]:
            raise RuntimeError("Reused reference changed")
        return
    path=Path(group["result_file"])
    if path.exists():
        result=read_json(path)
        group["status"]=result["status"]
        group["completed_run_count"]=sum(run.get("status")=="complete"
                                           for runs in result["final_runs"].values() for run in runs.values())
        if result["status"]=="complete":
            group["result_sha256"]=hash_file(path)
        if result.get("error"):
            group["error"]=result["error"]


def run_driver(args):
    manifest_path,manifest=initialize_grid(args)
    if manifest["status"]=="complete":
        print("Grid already complete: "+str(manifest_path),flush=True)
    else:
        pending=[]
        for group in manifest["groups"]:
            refresh_group(group)
            if group["status"]!="complete":
                pending.append(group)
        manifest.update(status="running",resumed_unix=time.time())
        write_json(manifest_path,manifest)
        active={}
        failed=None
        try:
            while pending or active:
                while pending and len(active)<args.jobs and failed is None:
                    group=pending.pop(0)
                    stdout_path=Path(group["result_file"]).parent/"worker_stdout.log"
                    stream=stdout_path.open("a",encoding="utf-8",buffering=1)
                    stream.write("\nGRID WORKER LAUNCH {}\n".format(time.time()));stream.flush()
                    command=[sys.executable,"-u","-B",str(Path(__file__).resolve()),"--worker-group",group["id"],
                             "--out",str(args.out),"--device",args.device,"--jobs",str(args.jobs),"--no-postprocess"]
                    if args.smoke:
                        command.append("--smoke")
                    process=subprocess.Popen(command,cwd=str(SOURCE),stdout=stream,stderr=subprocess.STDOUT)
                    active[group["id"]]=(process,stream,group)
                    group.update(status="running",worker_process_id=process.pid,worker_stdout_file=str(stdout_path))
                    print("Launched "+group["id"]+" pid="+str(process.pid),flush=True)
                    write_json(manifest_path,manifest)
                for key,(process,stream,group) in list(active.items()):
                    code=process.poll()
                    if code is None:
                        continue
                    stream.close();del active[key]
                    refresh_group(group)
                    group["worker_exit_code"]=code
                    if code!=0 or group["status"]!="complete":
                        group["status"]="failed"
                        failed="Worker {} failed (exit {}); inspect {}".format(key,code,group["worker_stdout_file"])
                    print("Finished {} status={} runs={}".format(key,group["status"],group.get("completed_run_count",0)),flush=True)
                    write_json(manifest_path,manifest)
                if failed and not active:
                    raise RuntimeError(failed)
                if active:
                    time.sleep(3)
            for group in manifest["groups"]:
                refresh_group(group)
            if not all(group["status"]=="complete" for group in manifest["groups"]):
                raise RuntimeError("Not all eight grid groups are complete")
            verify_hashes(manifest["source_hashes"])
            verify_hashes(read_json(manifest["protected_files_file"]))
            manifest.update(status="complete",completed_unix=time.time(),new_training_run_count=140,
                            verified_reused_run_count=20,total_run_count=160,protected_original_files_unchanged=True)
            write_json(manifest_path,manifest)
        except BaseException:
            # A killed partial worker leaves its pre-recorded attempt in place;
            # resume always uses the next attempt and keeps the partial logs.
            for process,stream,group in active.values():
                process.terminate()
            for process,stream,group in active.values():
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill();process.wait()
                stream.close()
            manifest.update(status="failed",error=traceback.format_exc(),failed_unix=time.time())
            write_json(manifest_path,manifest)
            raise
    if not args.no_postprocess:
        verifier=SOURCE/"verify_cnn_ablation_grid.py"
        plotter=SOURCE/"plot_cnn_ablation_grid.py"
        for path in (verifier,plotter):
            if not path.is_file():
                raise RuntimeError("Training is saved, but postprocessing is unavailable: "+str(path))
        for group in manifest["groups"]:
            if group["origin"]!="new_training":
                continue
            result=Path(group["result_file"])
            report_path=result.parent/"validation_report.json"
            if report_path.exists():
                report=read_json(report_path)
                if report.get("status")=="passed" and report.get("input_sha256")==hash_file(result):
                    continue
                raise RuntimeError("Existing group verification does not match; retained for review: "+str(report_path))
            subprocess.run([sys.executable,"-B",str(verifier),"--group",str(result)],cwd=str(SOURCE),check=True)
        subprocess.run([sys.executable,"-B",str(verifier),"--input",str(manifest_path)],cwd=str(SOURCE),check=True)
        subprocess.run([sys.executable,"-B",str(plotter),"--input",str(manifest_path)],cwd=str(SOURCE),check=True)
    print("Grid manifest: "+str(manifest_path),flush=True)
    return manifest_path


def main(argv=None):
    args=parse_args(argv)
    if args.worker_group:
        return run_worker(args)
    return run_driver(args)


if __name__=="__main__":
    main()

"""Independently recompute the final metrics of the fixed CNN ablation grid.

No training or training evaluator is imported. The independent CNN, explicit
5,500-example honest concatenation, and six-metric evaluation below are copied
unchanged from BASE/runs_cnn_component_ablation/replay_cnn_final_metrics.py.
Only preflight/group dispatch differs. Existing reports are never overwritten.
Run GPU replay after formal training finishes, to avoid competing for its GPU.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


sys.dont_write_bytecode = True
SOURCE = Path(__file__).resolve().parent
BASE = SOURCE.parent
SEEDS = (42, 43, 44, 45, 46)
VARIANTS = ("full", "polyak", "subgradient", "no_ef21")
SETTING = dict(id="original_main", purpose="fixed_original_main_no_tuning",
               gamma=0.01, beta=0.1, prox_lam=1e-4, compress_ratio=0.1)
FIELDS = ("train_ce", "l1_norm", "l1_penalty", "train_objective", "test_accuracy", "test_ce")
TOLERANCES = dict(train_ce=2e-6, l1_norm=1e-9, l1_penalty=1e-9,
                  train_objective=2e-6, test_accuracy=0.0, test_ce=2e-6)
GROUP_EXPERIMENT = "nonconvex_cnn_ablation_grid_group_v1"
ATTACKS = {"SF": "sign_flip", "IPM": "ipm", "LF": "label_flip", "ALIE": "alie"}
AGGREGATORS = {"RFA": "rfa", "CWTM": "cwtm"}
REFERENCE_PARTITION_DIGEST = "a6ba6f0bb22c4d18dcb37a3a0201ef4c9323140a9ad726a7b50ec8b8159da004"
REFERENCE_REPLAY_SHA256 = "ba457e56968ab852bdef7a2ad43832499b83cb12d836644599d08bd590aff7ee"
MNIST_SHA256 = {
    "MNIST/raw/t10k-images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "MNIST/raw/t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "MNIST/raw/t10k-labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    "MNIST/raw/t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "MNIST/raw/train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "MNIST/raw/train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "MNIST/raw/train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    "MNIST/raw/train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    require(directory in path.parents, "Artifact is outside experiment directory: " + str(relative))
    require(path.is_file(), "Artifact does not exist: " + str(path))
    return path


def canonical_digest(payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def preflight(input_path):
    input_path = Path(input_path).resolve()
    results = json.loads(input_path.read_text(encoding="utf-8"))
    protocol = results["protocol"]
    require(results.get("status") == "complete", "Formal training is incomplete; replay must wait")
    require(results.get("new_training_run_count") == 20 and results.get("verified_reused_run_count") == 0,
            "Require twenty new runs and zero reused runs")
    require(not protocol.get("smoke"), "Smoke runs are not formal results")
    require(protocol.get("experiment") == GROUP_EXPERIMENT, "Wrong grid-group experiment")
    aggregator, attack = protocol.get("aggregator"), protocol.get("attack_name")
    require(aggregator in AGGREGATORS and attack in ATTACKS and protocol.get("attack") == "compressed_message_" + attack,
            "Group aggregation/attack identity differs")
    require(set(results.get("variants", {})) == set(VARIANTS), "Require four CNN variants")
    require(protocol.get("final_seeds") == list(SEEDS), "Require five paired seeds 42 through 46")
    require(protocol.get("shared_setting") == SETTING, "Fixed hyperparameters differ")
    expected = dict(dataset="MNIST", model="cnn", model_dimension=268362, input_shape=[1, 32, 32],
                    clients=20, attack_num=9, batch_size=10, training_pool_size=10000, test_size=1000,
                    final_rounds=1000, eval_batch_size=256, partition_seed=42, L1_includes_bias=True,
                    tune_budget=0, tuning_budget_per_variant=0)
    for key, value in expected.items():
        require(protocol.get(key) == value, "Fixed CNN protocol differs: " + key)
    config = protocol["original_main_config"]
    expected_config = dict(batch_size=10, attack_num=9, attack_type=ATTACKS[attack], robust_agg=AGGREGATORS[aggregator],
                           assumed_byz=9, prox_type="l1", compress_method="topk", gamma=0.01,
                           beta=0.1, prox_lam=1e-4, compress_ratio=0.1)
    for key, value in expected_config.items():
        require(config.get(key) == value, "Original-main configuration differs: " + key)
    groups = results.get("final_runs", {})
    require(set(groups) == set(map(str, SEEDS)), "Run groups differ from the five paired seeds")
    for seed in SEEDS:
        group = groups[str(seed)]
        require(set(group) == set(VARIANTS), "Incomplete variant group for seed " + str(seed))
        for variant in VARIANTS:
            run = group[variant]
            require(run.get("status") == "complete" and run.get("origin") == "new_training" and run.get("phase") == "final",
                    "Incomplete or reused run")
            require(run.get("seed") == seed and run.get("variant") == variant, "Run identity differs")
            require(run.get("setting") == SETTING, "Run hyperparameters differ")
            require(run.get("metrics") and run["metrics"][-1].get("round") == 1000, "Run does not end at round 1000")
            require(all(math.isfinite(run["metrics"][-1][name]) for name in FIELDS), "Nonfinite saved metric")
            inside(input_path.parent, run["final_checkpoint"])
    frozen = results.get("source_hashes", {})
    require(len(frozen) >= 22, "Require original twenty training sources plus grid runner/runtime adapter")
    source_relative = protocol.get("source_sha256", {})
    require(len(source_relative) == len(frozen), "Source hash manifest sizes differ")
    require(any(Path(name).name == "grid_runtime.py" for name in frozen), "Runtime adapter missing from frozen sources")
    require(any("grid" in Path(name).stem and "train" in Path(name).stem for name in frozen), "Grid runner missing from frozen sources")
    for relative, expected_hash in source_relative.items():
        path = (SOURCE / relative).resolve()
        require(SOURCE in path.parents, "Source path escapes SOURCE")
        require(frozen.get(str(path)) == expected_hash, "Absolute and relative source manifests differ")
        require(sha256(path) == expected_hash, "Frozen source changed: " + relative)
    data_root = Path(protocol["data_root"]).resolve()
    data_hashes = protocol.get("data_file_sha256", {})
    normalized_data = {name.replace("\\", "/"): value for name, value in data_hashes.items()}
    require(normalized_data == MNIST_SHA256, "Raw-MNIST manifest differs from the original CNN data")
    for relative, expected_hash in data_hashes.items():
        path = (data_root / relative).resolve()
        require(data_root in path.parents, "Data path escapes MNIST root")
        require(sha256(path) == expected_hash, "MNIST file changed: " + relative)
    partition_path = inside(input_path.parent, protocol["partition_file"])
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    require(canonical_digest(partition) == protocol["final_partition_sha256"] == REFERENCE_PARTITION_DIGEST,
            "Partition differs from the original paired CNN experiment")
    require(partition.get("specification") == dict(rule="independent_uniform_sampling_without_replacement_within_client",
            pool_size=10000, clients=20, samples_per_client=500, partition_seed=42, cross_client_overlap_allowed=True),
            "Partition specification differs")
    indices = partition["client_indices"]
    require(len(indices) == 20 and protocol.get("final_samples_per_client") == [500] * 20, "Client data counts differ")
    for values in indices:
        require(len(values) == len(set(values)) == 500, "Invalid local count or local duplicate")
        require(all(type(index) is int and 0 <= index < 10000 for index in values), "Invalid partition index")
    honest_indices = [index for local_indices in indices[9:] for index in local_indices]
    require(len(honest_indices) == 5500, "Honest concatenation must contain 5500 examples")
    evidence = dict(input_sha256=sha256(input_path), source_file_count=len(frozen), source_sha256_verified=True,
                    raw_mnist_sha256_verified=True, raw_mnist_file_count=len(data_hashes), partition_sha256=sha256(partition_path),
                    canonical_partition_sha256=canonical_digest(partition), honest_clients=list(range(9, 20)),
                    honest_concatenated_count=5500, honest_unique_count=len(set(honest_indices)), data_root=str(data_root),
                    aggregator=aggregator, attack=attack)
    return results, honest_indices, evidence


# Independent evaluation functions copied from the prior replay script follow.
# Their exact source SHA is recorded in REFERENCE_REPLAY_SHA256 above.


def make_model(torch):
    # Architecture is written here so that replay imports no training evaluator.
    class ReplayCNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = torch.nn.ReLU()
            self.maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv1 = torch.nn.Conv2d(1, 16, kernel_size=3, padding=1)
            self.conv2 = torch.nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.fc1 = torch.nn.Linear(32 * 8 * 8, 128)
            self.fc2 = torch.nn.Linear(128, 10)

        def forward(self, images):
            output = self.maxpool(self.relu(self.conv1(images)))
            output = self.maxpool(self.relu(self.conv2(output)))
            output = output.view(output.size(0), -1)
            return self.fc2(self.relu(self.fc1(output)))

    model = ReplayCNN()
    require(sum(parameter.numel() for parameter in model.parameters()) == 268362,
            "Independent CNN parameter count differs")
    return model


def parameter_sha256(state):
    hasher = hashlib.sha256()
    for name, tensor in state.items():
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def load_examples(data_root, honest_indices, torch):
    from torchvision.datasets import MNIST
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    train = MNIST(str(data_root), train=True, download=False, transform=transform)
    test = MNIST(str(data_root), train=False, download=False, transform=transform)
    # Explicit concatenation preserves each client's copy of shared examples.
    # The evaluator used by training instead multiplies unique-sample losses by
    # multiplicity weights, providing a distinct calculation to check here.
    train_x = torch.stack([train[index][0] for index in honest_indices])
    train_y = torch.tensor([int(train.targets[index]) for index in honest_indices], dtype=torch.long)
    test_x = torch.stack([test[index][0] for index in range(1000)])
    test_y = test.targets[:1000].clone()
    require(list(train_x.shape) == [5500, 1, 32, 32], "Training input shape differs")
    require(list(test_x.shape) == [1000, 1, 32, 32], "Test input shape differs")
    return train_x, train_y, test_x, test_y


def recompute(model, examples, device, torch):
    train_x, train_y, test_x, test_y = examples
    model.eval()
    train_loss_sum = test_loss_sum = 0.0
    correct = 0
    with torch.no_grad():
        for start in range(0, 5500, 256):
            logits = model(train_x[start:start + 256].to(device))
            losses = torch.nn.functional.cross_entropy(
                logits, train_y[start:start + 256].to(device), reduction="none")
            train_loss_sum += losses.to(torch.float64).sum().item()
        # Double accumulation over every parameter tensor includes all biases.
        l1_norm = sum(parameter.detach().abs().sum(dtype=torch.float64).item()
                      for parameter in model.parameters())
        for start in range(0, 1000, 256):
            logits = model(test_x[start:start + 256].to(device))
            targets = test_y[start:start + 256].to(device)
            losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
            test_loss_sum += losses.to(torch.float64).sum().item()
            correct += int((logits.argmax(dim=1) == targets).sum().item())
    values = dict(train_ce=train_loss_sum / 5500, l1_norm=l1_norm,
                  l1_penalty=1e-4 * l1_norm,
                  train_objective=train_loss_sum / 5500 + 1e-4 * l1_norm,
                  test_accuracy=correct / 1000, test_ce=test_loss_sum / 1000)
    require(all(math.isfinite(value) for value in values.values()), "Non-finite replay metric")
    return values, correct


def replay_group(input_path, device_choice="auto", output_directory=None):
    input_path = Path(input_path).resolve()
    out = Path(output_directory).resolve() if output_directory else input_path.parent
    output_path = out / "final_metrics_replay.json"
    require(not output_path.exists(), "Replay report already exists; no output may be overwritten")
    results, honest_indices, evidence = preflight(input_path)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    require(device_choice != "cuda" or torch.cuda.is_available(), "Requested CUDA is unavailable")
    device = torch.device("cuda" if device_choice == "auto" and torch.cuda.is_available()
                          else "cpu" if device_choice == "auto" else device_choice)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    started = time.perf_counter()
    examples = load_examples(Path(evidence["data_root"]), honest_indices, torch)
    report = dict(schema="cnn_ablation_grid_group_metric_replay_v1", status="running",
                  created_utc=datetime.now(timezone.utc).isoformat(), input=str(input_path), evidence=evidence,
                  device=str(device), torch=torch.__version__, replay_script_sha256=sha256(Path(__file__)),
                  independent_evaluation_source_sha256=REFERENCE_REPLAY_SHA256,
                  method="Independent CNN forward evaluation; concatenated honest local samples with repeats; sum CE / 5500 + lambda * double L1(all parameters including biases)",
                  train_examples=5500, test_examples=1000, batch_size=256, lambda_l1=1e-4,
                  absolute_tolerances=TOLERANCES, runs=[], failures=[])
    if device.type == "cuda":
        report["device_name"] = torch.cuda.get_device_name(device)
    for seed in SEEDS:
        for variant in VARIANTS:
            tick = time.perf_counter()
            run = results["final_runs"][str(seed)][variant]
            entry = dict(seed=seed, variant=variant, status="running")
            try:
                checkpoint_path = inside(input_path.parent, run["final_checkpoint"])
                require(checkpoint_path.name.endswith("_final_xT.pt") and
                        checkpoint_path != inside(input_path.parent, run["sampled_output_checkpoint"]),
                        "Terminal checkpoint points to the history-sampled output")
                file_sha = sha256(checkpoint_path)
                checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
                require(checkpoint.get("round") == 1000 and checkpoint.get("phase") == "final" and
                        checkpoint.get("seed") == seed and checkpoint.get("variant") == variant, "Checkpoint identity differs")
                require(checkpoint.get("setting") == SETTING, "Checkpoint settings differ")
                state = checkpoint["model_state_dict"]
                require(all(tensor.device.type == "cpu" and bool(torch.isfinite(tensor).all()) for tensor in state.values()),
                        "Checkpoint contains nonfinite or non-CPU tensors")
                state_sha = parameter_sha256(state)
                require(state_sha == run["final_parameter_sha256"] == checkpoint.get("parameter_sha256"), "Parameter SHA differs")
                saved = {name: run["metrics"][-1][name] for name in FIELDS}
                require(all(checkpoint["final_metrics"].get(name) == saved[name] for name in FIELDS), "Checkpoint/JSON metrics differ")
                model = make_model(torch)
                model.load_state_dict(state, strict=True)
                model.to(device)
                require(parameter_sha256(model.state_dict()) == state_sha, "Loaded model SHA differs")
                values, correct = recompute(model, examples, device, torch)
                comparisons = {}
                for name in FIELDS:
                    deviation = values[name] - saved[name]
                    passed = abs(deviation) <= TOLERANCES[name]
                    comparisons[name] = dict(saved=saved[name], replay=values[name], signed_deviation=deviation,
                                             absolute_deviation=abs(deviation), absolute_tolerance=TOLERANCES[name], passed=passed)
                    if not passed:
                        report["failures"].append("seed={} variant={} {} deviation={:.17g}".format(seed, variant, name, deviation))
                require(parameter_sha256(model.state_dict()) == state_sha, "Evaluation mutated model parameters")
                require(sha256(checkpoint_path) == file_sha, "Replay changed checkpoint file")
                entry.update(status="passed" if all(row["passed"] for row in comparisons.values()) else "failed", round=1000,
                             checkpoint=str(checkpoint_path), checkpoint_file_sha256=file_sha, parameter_sha256=state_sha,
                             checkpoint_file_unchanged=True, parameters_unchanged=True, test_correct_count=correct,
                             replay_metrics=values, comparisons=comparisons)
                del model, checkpoint, state
            except Exception as error:
                entry.update(status="failed", error=type(error).__name__ + ": " + str(error))
                report["failures"].append("seed={} variant={} {}".format(seed, variant, entry["error"]))
            entry["elapsed_seconds"] = time.perf_counter() - tick
            report["runs"].append(entry)
            print("Replay {} {} seed={} {:12s}: {} ({:.2f}s)".format(evidence["aggregator"], evidence["attack"], seed,
                  variant, entry["status"], entry["elapsed_seconds"]), flush=True)
    require(sha256(input_path) == evidence["input_sha256"], "Input results changed during replay")
    report.update(status="passed" if not report["failures"] else "failed", run_count=len(report["runs"]),
                  passed_run_count=sum(run["status"] == "passed" for run in report["runs"]),
                  failed_run_count=sum(run["status"] == "failed" for run in report["runs"]),
                  completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started,
                  input_results_unchanged=True)
    out.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("Replay report: " + str(output_path), flush=True)
    return report, output_path


def certified_replay(result_path, report_path, old=False):
    result_path, report_path = Path(result_path).resolve(), Path(report_path).resolve()
    data = json.loads(result_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    require(report.get("status") == "passed" and report.get("passed_run_count") == 20 and
            report.get("failed_run_count") == 0 and report.get("run_count") == 20, "Existing replay report is not a complete pass")
    require(report.get("evidence", {}).get("input_sha256") == sha256(result_path), "Replay input SHA differs")
    require(report.get("absolute_tolerances") == TOLERANCES, "Replay tolerances differ")
    if old:
        bundle = json.loads((result_path.parent / "bundle_manifest.json").read_text(encoding="utf-8"))
        require(bundle.get("result_sha256") == sha256(result_path) and
                bundle.get("final_metrics_replay", {}).get("sha256") == sha256(report_path), "Old replay bundle provenance differs")
    else:
        require(report.get("schema") == "cnn_ablation_grid_group_metric_replay_v1" and
                report.get("replay_script_sha256") == sha256(Path(__file__)), "New replay source/report schema differs")
    runs = report.get("runs", [])
    require(len(runs) == 20 and {(row.get("seed"), row.get("variant")) for row in runs} ==
            {(seed, variant) for seed in SEEDS for variant in VARIANTS}, "Replay run identities differ")
    for row in runs:
        require(row.get("status") == "passed" and row.get("parameters_unchanged") is True and
                row.get("checkpoint_file_unchanged") is True, "Replay contains an uncertified final model")
        run = data["final_runs"][str(row["seed"])][row["variant"]]
        checkpoint = inside(result_path.parent, run["final_checkpoint"])
        require(row.get("parameter_sha256") == run["final_parameter_sha256"] and
                row.get("checkpoint_file_sha256") == sha256(checkpoint), "Saved model no longer matches replay certificate")
        require(set(row.get("comparisons", {})) == set(FIELDS) and
                all(value.get("passed") is True for value in row["comparisons"].values()), "Replay comparisons incomplete")
    return report


def replay_grid(input_path, device_choice="auto", output_directory=None):
    input_path = Path(input_path).resolve()
    grid = json.loads(input_path.read_text(encoding="utf-8"))
    require(grid.get("schema") == "cnn_ablation_grid_v1" and grid.get("status") == "complete", "Grid training is incomplete")
    groups = grid.get("groups", [])
    expected_ids = {"{}_{}".format(a.lower(), b.lower()) for a in AGGREGATORS for b in ATTACKS}
    require(len(groups) == 8 and {row.get("id") for row in groups} == expected_ids, "Require all eight groups")
    out = Path(output_directory).resolve() if output_directory else input_path.parent
    output_path = out / "grid_final_metrics_replay.json"
    require(not output_path.exists(), "Grid replay report already exists; no output may be overwritten")
    input_sha = sha256(input_path)
    started, rows = time.perf_counter(), []
    for group in groups:
        path = Path(group["result_file"]).resolve()
        require(group.get("status") == "complete" and group.get("result_sha256") == sha256(path), "Grid group identity/SHA differs")
        old = group.get("origin") == "reused_verified"
        require((old and group["id"] == "cwtm_ipm") or (group.get("origin") == "new_training" and group["id"] != "cwtm_ipm"),
                "Expected seven new groups and original CWTM/IPM")
        replay_path = Path(group.get("replay_file", path.parent / "final_metrics_replay.json")).resolve()
        if replay_path.exists():
            report = certified_replay(path, replay_path, old=old)
            action = "existing_verified"
        else:
            require(not old, "Original replay certificate is missing; do not alter the old experiment")
            require(replay_path == path.parent / "final_metrics_replay.json", "Custom replay path must already exist")
            report, replay_path = replay_group(path, device_choice)
            require(report.get("status") == "passed", "Group replay failed: " + group["id"])
            action = "new_replay"
        rows.append(dict(id=group["id"], origin=group["origin"], action=action, status=report["status"],
                         result_file=str(path), result_sha256=sha256(path), replay_file=str(replay_path),
                         replay_sha256=sha256(replay_path), passed_run_count=report["passed_run_count"]))
    require(sha256(input_path) == input_sha, "Grid manifest changed during replay")
    report = dict(schema="cnn_ablation_grid_metric_replay_v1", status="passed", input=str(input_path), input_sha256=input_sha,
                  replay_script_sha256=sha256(Path(__file__)), generated_at_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.perf_counter() - started, groups=rows, group_count=8, passed_run_count=160,
                  new_training_groups=7, reused_verified_groups=1, absolute_tolerances=TOLERANCES)
    out.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return report, output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--group", type=Path)
    mode.add_argument("--input", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, help="Fresh optional report output directory")
    args = parser.parse_args(argv)
    report, path = replay_group(args.group, args.device, args.out) if args.group else replay_grid(args.input, args.device, args.out)
    print(json.dumps(dict(status=report["status"], passed_run_count=report["passed_run_count"], report=str(path))))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

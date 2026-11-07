"""CIFAR-10 data pairing and explicit BatchNorm policy for the server package.

Training uses ordinary train-mode BN batch statistics. The gradient caller must
wrap every forward/backward in ``preserve_bn_buffers`` so persistent running
statistics are not updated once for Polyak but twice for STORM. BN affine
parameters remain trainable and are part of the communicated parameter vector.

Accuracy evaluation uses an independent model copy, recalibrated on a fixed
honest TRAINING-image subset. This is an offline benchmark evaluator with
training-data access, not an additional federated data-transfer protocol. No
test image is used for calibration, and no calibrated buffer is written back
to the optimization model. Calibration time is returned for explicit logging.
"""

import copy
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset


BN_POLICY = {
    "name": "stateless_train_bn_with_offline_calibrated_eval",
    "training_normalization": "current minibatch statistics in train mode",
    "training_buffers": "snapshot and restore running_mean, running_var, num_batches_tracked for every stochastic gradient",
    "affine_parameters": "trainable; included in the common parameter vector and L1 objective",
    "evaluation": "deepcopy global model; reset and recalibrate BN on a fixed honest-training subset; then eval mode",
    "calibration_uses_test_data": False,
    "calibration_buffers_return_to_training": False,
    "calibration_data_access": "offline benchmark evaluator reads fixed training images; not a claim of data-free server calibration",
    "calibration_estimator": "PyTorch cumulative average of fixed calibration-minibatch BN moments (momentum=None)",
    "bn_running_buffer_training_communication_bits": 0,
}


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(name + " must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(name + " must be at least " + str(minimum))
    return value


def _limit_dataset(dataset, limit, name):
    if limit is None:
        return dataset
    limit = _integer(limit, name, 1)
    if limit > len(dataset):
        raise ValueError("{}={} exceeds available {} examples".format(name, limit, len(dataset)))
    return dataset if limit == len(dataset) else Subset(dataset, range(limit))


def load_cifar10(data_root, train_limit=50000, test_limit=10000, download=False):
    """Load RGB 32x32 CIFAR-10 using ToTensor only, without random augmentation.

    The optional limits take the first examples before the common IID split.
    A download occurs only when the caller explicitly supplies download=True.
    """
    from torchvision import transforms
    from torchvision.datasets import CIFAR10

    transform = transforms.ToTensor()
    train = CIFAR10(root=str(Path(data_root).expanduser()), train=True,
                    download=bool(download), transform=transform)
    test = CIFAR10(root=str(Path(data_root).expanduser()), train=False,
                   download=bool(download), transform=transform)
    return (_limit_dataset(train, train_limit, "train_limit"),
            _limit_dataset(test, test_limit, "test_limit"))


def make_partition(dataset_size, n_clients, seed):
    """Balanced, mutually exclusive IID allocation covering every training item."""
    dataset_size = _integer(dataset_size, "dataset_size", 1)
    n_clients = _integer(n_clients, "n_clients", 1)
    seed = _integer(seed, "partition seed")
    if dataset_size < n_clients:
        raise ValueError("Every client needs at least one training example")
    permutation = np.random.default_rng(seed).permutation(dataset_size)
    return [np.asarray(part, dtype=np.int64).copy()
            for part in np.array_split(permutation, n_clients)]


def _validated_partition(partitions, dataset_size):
    dataset_size = _integer(dataset_size, "dataset_size", 1)
    if not isinstance(partitions, (list, tuple)) or not partitions:
        raise ValueError("partitions must contain at least one client")
    arrays = []
    for part in partitions:
        array = np.asarray(part)
        if (array.ndim != 1 or array.size == 0
                or not np.issubdtype(array.dtype, np.integer)):
            raise ValueError("Every client allocation must be a nonempty integer vector")
        arrays.append(np.asarray(array, dtype=np.int64))
    joined = np.concatenate(arrays)
    if joined.size != dataset_size or not np.array_equal(np.sort(joined), np.arange(dataset_size)):
        raise ValueError("Partition must allocate every example exactly once")
    lengths = [len(part) for part in arrays]
    if max(lengths) - min(lengths) > 1:
        raise ValueError("Partition must be balanced (client sizes differ by at most one)")
    return arrays


def partition_arrays_sha256(partitions):
    """Canonical little-endian int64 array hash, independent of NPZ ZIP metadata."""
    digest = hashlib.sha256()
    for part in partitions:
        values = np.asarray(part, dtype="<i8")
        digest.update(len(values).to_bytes(8, "little", signed=False))
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_partition(path, partitions, seed, dataset_size, calibration_indices=None):
    """Save immutable NPZ indices plus a JSON metadata/SHA sidecar.

    Client arrays are named client_000, client_001, ... . ``allow_pickle=False``
    is sufficient to read all arrays. Existing files are never overwritten.
    """
    path = Path(path)
    metadata_path = path.with_suffix(".meta.json")
    if path.exists() or metadata_path.exists():
        raise FileExistsError("Partition output already exists: " + str(path))
    arrays = _validated_partition(partitions, dataset_size)
    seed = _integer(seed, "partition seed")
    payload = {"client_{:03d}".format(i): values for i, values in enumerate(arrays)}
    payload["partition_seed"] = np.asarray(seed, dtype=np.int64)
    payload["dataset_size"] = np.asarray(dataset_size, dtype=np.int64)
    calibration_hash = None
    if calibration_indices is not None:
        calibration = np.asarray(calibration_indices)
        if (calibration.ndim != 1 or not np.issubdtype(calibration.dtype, np.integer)
                or calibration.size == 0 or np.unique(calibration).size != calibration.size
                or calibration.min() < 0 or calibration.max() >= dataset_size):
            raise ValueError("Invalid calibration indices")
        calibration = np.asarray(calibration, dtype=np.int64)
        payload["calibration_indices"] = calibration
        calibration_hash = hashlib.sha256(calibration.astype("<i8", copy=False).tobytes()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    metadata = {
        "schema": "cifar10_iid_partition_v1", "rule": "seeded permutation and numpy.array_split",
        "seed": seed, "dataset_size": int(dataset_size), "n_clients": len(arrays),
        "client_sizes": [len(part) for part in arrays], "all_examples_allocated": True,
        "mutually_exclusive": True, "balanced": True,
        "partition_arrays_sha256": partition_arrays_sha256(arrays),
        "npz_sha256": _file_sha256(path), "calibration_indices_sha256": calibration_hash,
    }
    with metadata_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return metadata


def cifar10_file_hashes(data_root):
    """SHA256 of present official CIFAR batch files; this never downloads data."""
    folder = Path(data_root).expanduser() / "cifar-10-batches-py"
    names = ["data_batch_{}".format(i) for i in range(1, 6)] + ["test_batch", "batches.meta"]
    return {name: _file_sha256(folder / name) for name in names if (folder / name).is_file()}


def _seed_loader_worker(worker_id):
    # The DataLoader generator determines torch.initial_seed for each worker.
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_client_loaders(train_dataset, indices, batch_size, run_seed, num_workers=0):
    """One isolated shuffle generator per client, shared across all variants.

    ``num_workers`` is PER CLIENT, so zero is the portable default. ToTensor
    contains no transform randomness. Keep this setting paired in every run.
    """
    batch_size = _integer(batch_size, "batch_size", 1)
    run_seed = _integer(run_seed, "run seed")
    num_workers = _integer(num_workers, "num_workers")
    loaders = []
    for client, part in enumerate(indices):
        if len(part) < batch_size:
            raise ValueError("Client {} has fewer than batch_size examples".format(client))
        generator = torch.Generator()
        generator.manual_seed(run_seed + client)
        loaders.append(DataLoader(
            Subset(train_dataset, np.asarray(part, dtype=np.int64).tolist()),
            batch_size=batch_size, shuffle=True, drop_last=True,
            num_workers=num_workers, generator=generator,
            worker_init_fn=_seed_loader_worker if num_workers else None,
        ))
    if not loaders:
        raise ValueError("At least one client loader is required")
    return loaders


def make_calibration_indices(partitions, attack_num, size, seed):
    """Fixed, distinct honest-training indices; Byzantine clients are [0, f)."""
    attack_num = _integer(attack_num, "attack_num")
    size = _integer(size, "calibration size", 1)
    seed = _integer(seed, "calibration seed")
    if attack_num >= len(partitions):
        raise ValueError("At least one honest client is required for BN calibration")
    pool = np.unique(np.concatenate([np.asarray(part, dtype=np.int64)
                                     for part in partitions[attack_num:]]))
    if pool.size == 0:
        raise ValueError("Honest-training calibration pool is empty")
    chosen = np.random.default_rng(seed).permutation(pool)[:min(size, len(pool))]
    return np.asarray(chosen, dtype=np.int64)


def sync_device(device):
    """Synchronize CUDA before/after wall-time intervals; CPU is a no-op."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def preserve_bn_buffers(model):
    """Restore only persistent BN buffers, including on failed forward/backward.

    This does not freeze normalization, affine gradients, or the train/eval
    flag. The caller explicitly calls model.train() for stochastic gradients.
    """
    snapshots = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(module, name)
                snapshots.append((module, name, None if value is None else value.detach().clone()))
    try:
        yield
    finally:
        with torch.no_grad():
            for module, name, saved in snapshots:
                current = getattr(module, name)
                if saved is None:
                    module._buffers[name] = None
                elif current is None:
                    module._buffers[name] = saved
                else:
                    current.copy_(saved)


def calibrate_bn_copy(model, calibration_loader, device):
    """Return an independent inference model and synchronized calibration time.

    The loader must contain the fixed honest TRAINING subset without random
    augmentation or shuffle. Targets are ignored. BN moments are averaged over
    its deterministic minibatches; no gradient is computed or parameter changed.
    """
    device = torch.device(device)
    sync_device(device)
    started = time.perf_counter()
    calibrated = copy.deepcopy(model).to(device)
    calibrated.eval()
    batch_norms = [module for module in calibrated.modules()
                   if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    momenta = [module.momentum for module in batch_norms]
    for module in batch_norms:
        if not module.track_running_stats:
            raise ValueError("BN calibration requires track_running_stats=True")
        module.reset_running_stats()
        module.momentum = None
        module.train(True)
    observed = 0
    try:
        with torch.no_grad():
            for batch in calibration_loader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                calibrated(inputs.to(device, non_blocking=True))
                observed += int(inputs.shape[0])
        if observed == 0:
            raise ValueError("BN calibration loader is empty")
    finally:
        for module, momentum in zip(batch_norms, momenta):
            module.momentum = momentum
        calibrated.eval()
    sync_device(device)
    return calibrated, time.perf_counter() - started


def evaluate_classifier(model, loader, device):
    """Inference-mode CE/accuracy over all loader examples, weighted by size.

    Use the same calibrated copy for train-objective CE and test accuracy.
    This inference-model CE is not mislabeled as an exact train-BN full gradient.
    """
    device = torch.device(device)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    ce_sum, correct, count = 0.0, 0, 0
    try:
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, dtype=torch.long, non_blocking=True)
                logits = model(inputs)
                ce_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
                correct += int((logits.argmax(dim=1) == targets).sum().item())
                count += int(targets.numel())
    finally:
        for module, training in modes:
            module.training = training
    if count == 0:
        raise ValueError("Evaluation loader is empty")
    return {"ce": ce_sum / count, "accuracy": correct / count, "n": count}

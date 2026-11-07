"""Offline MNIST data, exact legacy partition, and matched heterogeneity data.

The four official gzip IDX archives are bundled. No dataset download or
experiment runs at import. Preprocessing follows the original experiment:
PIL bilinear resize from 28x28 to 32x32, then FP32 / 255, without normalization.

Legacy studies reuse the original 20 x 500 sampled indices, including allowed
cross-client overlap. Heterogeneity has its own common balanced-disjoint IID
control. Its label-Dirichlet weights are balanced to identical client sample
counts and empirical class totals before deterministic integer allocation.
"""

import gzip
import hashlib
import json
from pathlib import Path
import struct
from collections import deque

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset


HERE = Path(__file__).resolve().parent
MNIST_GZIP_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
PREPROCESSING = "PIL bilinear Resize((32,32)); uint8 to FP32 tensor /255; no normalization or augmentation"
PARTITION_POLICIES = {
    "legacy_iid": "exact bundled original independently sampled 500/client indices; cross-client overlap allowed",
    "balanced_iid": "seeded permutation and numpy.array_split; disjoint, all allocated, equal client sizes",
    "balanced_dirichlet": "per-label Dirichlet(alpha across clients), positive-weight iterative proportional fitting to exact client-size/class-total margins, deterministic floor-plus-residual-max-flow integer allocation; disjoint and all allocated",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _raw_directory(root):
    root = Path(root).expanduser().resolve()
    candidates = (root / "MNIST" / "raw", root / "raw", root)
    for candidate in candidates:
        if all((candidate / name).is_file() for name in MNIST_GZIP_MD5):
            return candidate
    raise FileNotFoundError(
        "Bundled MNIST gzip archives are missing. Supply --data-root pointing to "
        "the package data directory (containing MNIST/raw). No automatic "
        "download is enabled. Searched: " + ", ".join(str(p) for p in candidates))


def _read_idx(path, expected_magic, expected_count, limit=None):
    archive = Path(path).read_bytes()
    expected_md5 = MNIST_GZIP_MD5[Path(path).name]
    if hashlib.md5(archive).hexdigest() != expected_md5:
        raise ValueError("MNIST archive checksum failed: " + str(path))
    raw = gzip.decompress(archive)
    magic, count = struct.unpack_from(">II", raw, 0)
    if magic != expected_magic or count != expected_count:
        raise ValueError("Unexpected MNIST IDX header: " + str(path))
    selected = count if limit is None or int(limit) <= 0 else int(limit)
    if selected > count:
        raise ValueError("The requested limit exceeds the MNIST split size")
    if expected_magic == 2051:
        rows, columns = struct.unpack_from(">II", raw, 8)
        if (rows, columns) != (28, 28) or len(raw) != 16 + count * rows * columns:
            raise ValueError("Unexpected MNIST image dimensions/length: " + str(path))
        # Validate the complete archive but retain only the requested prefix.
        # Do not copy all 60,000 images when the experiment selects 10,000.
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, columns)[:selected].copy()
    if len(raw) != 8 + count:
        raise ValueError("Unexpected MNIST label file length: " + str(path))
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("Unexpected MNIST labels: " + str(path))
    return labels[:selected].copy()


class OfflineMNIST(Dataset):
    """Cache the original deterministic Resize32 -> ToTensor prefix once.

    This matches the earlier MNIST CNN runner's cached evaluation/training
    data path. No full 60,000-example FP32 image tensor is built for the
    default 10,000-example experiment prefix.
    """

    def __init__(self, images, targets, limit):
        limit = len(images) if limit is None or int(limit) <= 0 else int(limit)
        if limit > len(images):
            raise ValueError("The requested limit exceeds the MNIST split size")
        self.targets = torch.as_tensor(targets[:limit].astype(np.int64), dtype=torch.long)
        self.data = torch.empty((limit, 1, 32, 32), dtype=torch.float32)
        interpolation = getattr(Image, "Resampling", Image).BILINEAR
        for index in range(limit):
            # torchvision MNIST uses Image.fromarray(img.numpy(), mode='L').
            # torchvision PIL Resize/BILINEAR calls this same Pillow resize.
            image = Image.fromarray(images[index], mode="L")
            image = image.resize((32, 32), resample=interpolation)
            pixels = np.array(image, dtype=np.uint8, copy=True)
            tensor = torch.from_numpy(pixels).unsqueeze(0).to(dtype=torch.float32).div(255)
            self.data[index].copy_(tensor)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], int(self.targets[index])


def load_mnist(root, train_limit=10000, test_limit=1000, download=False):
    """Load bundled official data without network use.

    The bundle contains the full 60,000/10,000 archives. The experiment uses
    the original recorded prefix limits 10,000/1,000 unless changed explicitly.
    The download argument is accepted for interface compatibility only.
    """
    if download:
        raise ValueError("This offline package never downloads data at runtime; omit --download")
    raw = _raw_directory(root)
    train_images = _read_idx(raw / "train-images-idx3-ubyte.gz", 2051, 60000, train_limit)
    train_targets = _read_idx(raw / "train-labels-idx1-ubyte.gz", 2049, 60000, train_limit)
    test_images = _read_idx(raw / "t10k-images-idx3-ubyte.gz", 2051, 10000, test_limit)
    test_targets = _read_idx(raw / "t10k-labels-idx1-ubyte.gz", 2049, 10000, test_limit)
    return (OfflineMNIST(train_images, train_targets, train_limit),
            OfflineMNIST(test_images, test_targets, test_limit))


def mnist_file_hashes(root):
    raw = _raw_directory(root)
    return {"MNIST/raw/" + name: _sha256(raw / name) for name in sorted(MNIST_GZIP_MD5)}


def _label_array(labels, dataset_size):
    if labels is None:
        raise ValueError("Dataset labels are required for this partition operation")
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    if labels.shape != (dataset_size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected one integer label for every training example")
    if np.any(labels < 0) or np.any(labels > 9):
        raise ValueError("Only the ten MNIST labels are supported")
    return labels.astype(np.int64, copy=False)


def _integer_table(expectation, row_totals, column_totals):
    """Exact integer margins by deterministic residual maximum flow.

    Each cell starts at floor(expectation) and can receive at most one extra
    sample. Residual edges are ordered by decreasing fractional remainder;
    reverse edges permit reassignment when a greedy choice blocks a margin.
    """
    allocation = np.floor(expectation).astype(np.int64)
    row_need = np.asarray(row_totals, dtype=np.int64) - allocation.sum(axis=1)
    col_need = np.asarray(column_totals, dtype=np.int64) - allocation.sum(axis=0)
    if np.any(row_need < 0) or np.any(col_need < 0) or row_need.sum() != col_need.sum():
        raise ValueError("Invalid balanced rounding residuals")
    rows, columns = allocation.shape
    source, sink = rows + columns, rows + columns + 1
    graph = [[] for _ in range(sink + 1)]

    def edge(start, end, capacity):
        forward = [end, len(graph[end]), int(capacity)]
        backward = [start, len(graph[start]), 0]
        graph[start].append(forward)
        graph[end].append(backward)
        return forward

    for i in range(rows):
        edge(source, i, row_need[i])
    fractional = expectation - np.floor(expectation)
    cells = {}
    for i in range(rows):
        for label in sorted(range(columns), key=lambda c: (-fractional[i, c], c)):
            cells[i, label] = edge(i, rows + label, 1)
    for label in range(columns):
        edge(rows + label, sink, col_need[label])
    remaining = int(row_need.sum())
    while remaining:
        parent = {source: None}
        waiting = deque([source])
        while waiting and sink not in parent:
            node = waiting.popleft()
            for position, item in enumerate(graph[node]):
                target, reverse_position, capacity = item
                if capacity > 0 and target not in parent:
                    parent[target] = (node, position)
                    waiting.append(target)
        if sink not in parent:
            raise RuntimeError("Could not round balanced Dirichlet counts to exact margins")
        amount, node = remaining, sink
        while node != source:
            previous, position = parent[node]
            amount = min(amount, graph[previous][position][2])
            node = previous
        node = sink
        while node != source:
            previous, position = parent[node]
            item = graph[previous][position]
            item[2] -= amount
            graph[node][item[1]][2] += amount
            node = previous
        remaining -= amount
    for (i, label), item in cells.items():
        allocation[i, label] += 1 - item[2]
    if (not np.array_equal(allocation.sum(axis=1), row_totals)
            or not np.array_equal(allocation.sum(axis=0), column_totals)):
        raise AssertionError("Balanced integer allocation margins differ")
    return allocation


def _balanced_dirichlet(labels, n_clients, seed, alpha):
    if alpha is None or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Dirichlet alpha must be finite and positive")
    rng = np.random.default_rng(seed)
    size = len(labels)
    row_totals = np.full(n_clients, size // n_clients, dtype=np.int64)
    row_totals[:size % n_clients] += 1
    col_totals = np.bincount(labels, minlength=10)
    active_labels = np.flatnonzero(col_totals)
    # This is the conventional label-wise Dirichlet concentration, followed
    # by an explicit balancing step to prevent sample-count confounding.
    weights = rng.dirichlet(np.full(n_clients, float(alpha)), size=len(active_labels)).T
    table = np.maximum(weights, np.finfo(np.float64).tiny)
    active_totals = col_totals[active_labels]
    for _ in range(10000):
        table *= (row_totals / table.sum(axis=1))[:, None]
        table *= (active_totals / table.sum(axis=0))[None, :]
        error = max(float(np.max(np.abs(table.sum(axis=1) - row_totals))),
                    float(np.max(np.abs(table.sum(axis=0) - active_totals))))
        if error < 1e-7:
            break
    else:
        raise RuntimeError("Balanced Dirichlet proportional fitting did not converge")
    allocation = _integer_table(table, row_totals, active_totals)
    parts = [[] for _ in range(n_clients)]
    for position, label in enumerate(active_labels):
        pool = np.flatnonzero(labels == label)
        rng.shuffle(pool)
        offset = 0
        for client_id in range(n_clients):
            count = int(allocation[client_id, position])
            parts[client_id].extend(pool[offset:offset + count].tolist())
            offset += count
        if offset != len(pool):
            raise AssertionError("Not every label example was allocated")
    result = []
    for values in parts:
        values = np.asarray(values, dtype=np.int64)
        rng.shuffle(values)
        result.append(values)
    return result


def make_partition(dataset_size, n_clients, partition_seed, kind,
                   alpha=None, labels=None):
    if dataset_size <= 0 or n_clients <= 0 or dataset_size < n_clients:
        raise ValueError("Each client must receive at least one example")
    if partition_seed < 0:
        raise ValueError("Partition seed cannot be negative")
    if kind not in PARTITION_POLICIES:
        raise ValueError("Unknown partition kind: " + str(kind))
    if kind == "legacy_iid":
        if (dataset_size, n_clients, partition_seed) != (10000, 20, 42):
            raise ValueError("The exact legacy partition requires pool=10000, clients=20, seed=42")
        saved = json.loads((HERE / "reference_partition.json").read_text(encoding="utf-8"))
        specification = saved["specification"]
        if (specification["pool_size"] != dataset_size
                or specification["clients"] != n_clients
                or specification["partition_seed"] != partition_seed):
            raise ValueError("Bundled reference-partition settings differ")
        result = [np.asarray(part, dtype=np.int64) for part in saved["client_indices"]]
        if len(result) != n_clients or any(len(p) != 500 for p in result):
            raise ValueError("The bundled reference partition must have 500 examples/client")
    elif kind == "balanced_iid":
        permutation = np.random.default_rng(partition_seed).permutation(dataset_size)
        result = [part.astype(np.int64, copy=True) for part in np.array_split(permutation, n_clients)]
    else:
        result = _balanced_dirichlet(_label_array(labels, dataset_size), n_clients,
                                     partition_seed, alpha)
    if any(np.any(p < 0) or np.any(p >= dataset_size) or len(np.unique(p)) != len(p)
           for p in result):
        raise ValueError("Partition has invalid or repeated within-client indices")
    if kind != "legacy_iid":
        joined = np.concatenate(result)
        if len(joined) != dataset_size or len(np.unique(joined)) != dataset_size:
            raise AssertionError("Balanced partitions must be disjoint and allocate all examples")
    return result


def partition_arrays_sha256(partitions):
    digest = hashlib.sha256()
    for client_id, part in enumerate(partitions):
        indices = np.asarray(part, dtype="<i8")
        digest.update(struct.pack("<QQ", client_id, len(indices)))
        digest.update(indices.tobytes(order="C"))
    return digest.hexdigest()


def save_partition(path, partitions, partition_seed, dataset_size,
                   labels=None, kind="legacy_iid", alpha=None):
    """Create immutable NPZ and metadata, with the realized class histograms."""
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    if path.exists() or meta_path.exists():
        raise FileExistsError("Partition files already exist; verify and reuse rather than overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"client_{:03d}".format(i): np.asarray(p, dtype=np.int64)
               for i, p in enumerate(partitions)}
    payload.update(partition_seed=np.asarray(partition_seed, dtype=np.int64),
                   dataset_size=np.asarray(dataset_size, dtype=np.int64),
                   kind=np.asarray(kind), alpha=np.asarray(np.nan if alpha is None else alpha))
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    joined = np.concatenate(partitions)
    metadata = dict(schema="mnist_sensitivity_partition_v1", kind=kind,
                    rule=PARTITION_POLICIES[kind], alpha=alpha,
                    partition_seed=partition_seed, dataset_size=dataset_size,
                    n_clients=len(partitions), samples_per_client=[len(p) for p in partitions],
                    unique_allocated_samples=len(np.unique(joined)),
                    total_allocations=len(joined), cross_client_overlap_allowed=kind == "legacy_iid",
                    all_samples_allocated=len(np.unique(joined)) == dataset_size,
                    partition_arrays_sha256=partition_arrays_sha256(partitions),
                    npz_sha256=_sha256(path))
    if labels is not None:
        labels = _label_array(labels, dataset_size)
        histogram = np.stack([np.bincount(labels[p], minlength=10) for p in partitions])
        global_histogram = np.bincount(labels, minlength=10)
        probabilities = histogram / histogram.sum(axis=1, keepdims=True)
        positive_log = np.zeros_like(probabilities)
        mask = probabilities > 0
        positive_log[mask] = np.log(probabilities[mask])
        entropy = -(probabilities * positive_log).sum(axis=1)
        prior = global_histogram / global_histogram.sum()
        variation = 0.5 * np.abs(probabilities - prior[None, :]).sum(axis=1)
        metadata.update(label_histograms=histogram.tolist(),
                        global_label_histogram=global_histogram.tolist(),
                        per_client_label_entropy_nats=entropy.tolist(),
                        mean_label_entropy_nats=float(entropy.mean()),
                        per_client_total_variation_to_global=variation.tolist(),
                        mean_total_variation_to_global=float(variation.mean()))
    with meta_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return metadata


def make_client_loaders(dataset, partitions, batch_size, seed, num_workers=0):
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    if any(len(part) < batch_size for part in partitions):
        raise ValueError("Every client must contain a full minibatch")
    return [DataLoader(Subset(dataset, np.asarray(part, dtype=np.int64).tolist()),
                       batch_size=batch_size, shuffle=True, drop_last=True,
                       num_workers=num_workers, pin_memory=False,
                       generator=torch.Generator().manual_seed(int(seed) + client_id))
            for client_id, part in enumerate(partitions)]

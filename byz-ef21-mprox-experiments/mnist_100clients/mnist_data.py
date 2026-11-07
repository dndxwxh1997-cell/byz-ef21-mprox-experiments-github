"""Offline official MNIST loader reused from the sensitivity experiment."""

import gzip
import hashlib
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


MNIST_GZIP_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
PREPROCESSING = "PIL bilinear Resize((32,32)); uint8 to FP32 tensor /255; no normalization or augmentation"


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


def load_mnist(root, train_limit=10000, test_limit=1000):
    """Load bundled official data without network use.

    The bundle contains the full 60,000/10,000 archives. The experiment uses
    the original recorded prefix limits 10,000/1,000 unless changed explicitly.
    """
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

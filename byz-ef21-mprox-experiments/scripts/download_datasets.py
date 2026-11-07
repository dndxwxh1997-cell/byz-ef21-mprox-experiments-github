"""Download and install the official datasets for the selected experiments.

Run from any directory, for example:
    python scripts/download_datasets.py --dataset all
    python scripts/download_datasets.py --dataset mnist --target mnist_sensitivity

Only the Python standard library is required. Archives are cached in the
repository's .dataset_cache directory and checked against the official MD5
values used by torchvision. Existing data must match before it is reused.
Each installed file appears atomically, so an interrupted installation can
be retried. Dataset arrays, model code, and training are never loaded here.
"""

import argparse
import gzip
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MNIST_TARGETS = ("original", "mnist_ablation", "mnist_sensitivity",
                 "mnist_communication", "mnist_100clients")
CIFAR_TARGETS = ("cifar10_ablation", "cifar10_baselines")
TARGETS = MNIST_TARGETS + CIFAR_TARGETS
MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_ARCHIVES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_BATCHES = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
    "batches.meta": "5ff9c542aee3614f3951f8cda6e48888",
}


def checked_path(path):
    """Keep every writable path inside this repository."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Refusing a symbolic-link destination: " + str(path))
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError:
        raise ValueError("Destination escapes the repository: " + str(path))
    return resolved


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_existing(path, expected_md5):
    path = checked_path(path)
    if not path.exists():
        return False
    if not path.is_file() or md5_file(path) != expected_md5:
        raise ValueError("Existing data differs from the expected contents: " + str(path))
    return True


def publish_file(staged, destination, expected_md5):
    """Publish a verified staged file without replacing an existing file."""
    destination = checked_path(destination)
    if md5_file(staged) != expected_md5:
        raise ValueError("Checksum failed before installation: " + str(destination))
    if check_existing(destination, expected_md5):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Windows rename refuses to replace an existing path. On POSIX, a
        # hard link provides the same atomic create-if-absent behavior.
        if os.name == "nt":
            os.rename(staged, destination)
        else:
            os.link(staged, destination)
    except FileExistsError:
        check_existing(destination, expected_md5)


def cache_archive(filename, url, expected_md5):
    cache = checked_path(ROOT / ".dataset_cache")
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / filename
    if check_existing(destination, expected_md5):
        return destination
    print("Downloading " + filename, flush=True)
    with tempfile.NamedTemporaryFile(prefix=filename + ".", suffix=".part",
                                     dir=cache, delete=False) as stream:
        staged = Path(stream.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        publish_file(staged, destination, expected_md5)
    finally:
        staged.unlink(missing_ok=True)
    return destination


def copy_file(source, destination, expected_md5):
    destination = checked_path(destination)
    if check_existing(destination, expected_md5):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=destination.name + ".", suffix=".part",
                                     dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copyfile(source, staged)
        publish_file(staged, destination, expected_md5)
    finally:
        staged.unlink(missing_ok=True)


def extract_mnist(source, destination):
    """Install an uncompressed IDX file for torchvision's MNIST reader."""
    destination = checked_path(destination)
    with tempfile.NamedTemporaryFile(prefix=destination.name + ".", suffix=".part",
                                     dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        with gzip.open(source, "rb") as encoded, staged.open("wb") as output:
            shutil.copyfileobj(encoded, output)
        publish_file(staged, destination, md5_file(staged))
    finally:
        staged.unlink(missing_ok=True)


def install_mnist(targets):
    archives = {name: cache_archive(name, MNIST_BASE_URL + name, checksum)
                for name, checksum in MNIST_ARCHIVES.items()}
    for target in targets:
        relative = "datasets/MNIST/raw" if target == "original" else "data/MNIST/raw"
        raw = checked_path(ROOT / target / relative)
        for name, source in archives.items():
            copy_file(source, raw / name, MNIST_ARCHIVES[name])
            if target == "original":
                extract_mnist(source, raw / name[:-3])
        print("MNIST ready in " + str(raw), flush=True)


def extract_cifar_archive(archive_path, destination):
    """Extract regular CIFAR files into an otherwise empty temporary folder."""
    destination = checked_path(destination)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                    or not name.parts or name.parts[0] != "cifar-10-batches-py"
                    or not (member.isdir() or member.isfile())):
                raise ValueError("Unsafe or unexpected CIFAR archive member: " + member.name)
        for member in members:
            path = checked_path(destination / member.name)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
    extracted = destination / "cifar-10-batches-py"
    for name, checksum in CIFAR_BATCHES.items():
        if not check_existing(extracted / name, checksum):
            raise ValueError("Required CIFAR batch is missing: " + name)
    return extracted


def install_cifar(targets):
    archive = cache_archive(CIFAR_ARCHIVE, CIFAR_URL, CIFAR_MD5)
    cache = checked_path(ROOT / ".dataset_cache")
    with tempfile.TemporaryDirectory(prefix="cifar_extract_", dir=cache) as staging:
        extracted = extract_cifar_archive(archive, staging)
        files = sorted(path for path in extracted.rglob("*") if path.is_file())
        checksums = {path: md5_file(path) for path in files}
        for target in targets:
            root = checked_path(ROOT / target / "data/CIFAR10")
            copy_file(archive, root / CIFAR_ARCHIVE, CIFAR_MD5)
            for source in files:
                destination = root / "cifar-10-batches-py" / source.relative_to(extracted)
                copy_file(source, destination, checksums[source])
            print("CIFAR-10 ready in " + str(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "cifar10", "all"), default="all")
    parser.add_argument("--target", choices=TARGETS, nargs="+",
                        help="Experiment folders to populate. Defaults to all applicable folders.")
    args = parser.parse_args()
    selected = args.target or list(TARGETS)
    if len(selected) != len(set(selected)):
        parser.error("--target entries must be distinct")
    mnist = [name for name in MNIST_TARGETS if name in selected and args.dataset != "cifar10"]
    cifar = [name for name in CIFAR_TARGETS if name in selected and args.dataset != "mnist"]
    if not mnist and not cifar:
        parser.error("The selected targets do not use the selected dataset")
    for name in mnist + cifar:
        if not checked_path(ROOT / name).is_dir():
            parser.error("Experiment folder is missing: " + name)
    try:
        if mnist:
            install_mnist(mnist)
        if cifar:
            install_cifar(cifar)
    except (OSError, ValueError, tarfile.TarError, urllib.error.URLError) as error:
        parser.exit(1, "Dataset installation failed: " + str(error) + "\n")


if __name__ == "__main__":
    main()

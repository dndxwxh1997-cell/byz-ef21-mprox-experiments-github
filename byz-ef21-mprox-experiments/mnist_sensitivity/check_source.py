"""Check source integrity and optionally prepared MNIST data without importing experiments."""

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true",
                        help="Also verify prepared MNIST archives")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    python_files = sorted(root.glob("*.py"))
    for path in python_files:
        source = path.read_text(encoding="utf-8-sig")
        ast.parse(source, filename=path.name)
        compile(source, path.name, "exec")
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Package file changed: " + name)
    data = json.loads((root / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    archives = data["archives"] if args.check_data else []
    for entry in archives:
        path = root / entry["file"]
        archive = path.read_bytes()
        if hashlib.md5(archive).hexdigest() != entry["official_md5"]:
            raise ValueError("MNIST archive checksum failed: " + str(path))
        raw = gzip.decompress(archive)
        magic, count = struct.unpack_from(">II", raw, 0)
        if (magic != entry["idx_magic"] or count != entry["samples"]
                or len(raw) != entry["uncompressed_bytes"]):
            raise ValueError("MNIST IDX metadata differs: " + str(path))
    print(json.dumps(dict(status="static_package_checks_passed",
                          python_files=len(python_files), data_archives=len(archives),
                          experiment_modules_executed=False, model_forward_run=False,
                          partition_algorithm_run=False, training_run=False)))


if __name__ == "__main__":
    main()

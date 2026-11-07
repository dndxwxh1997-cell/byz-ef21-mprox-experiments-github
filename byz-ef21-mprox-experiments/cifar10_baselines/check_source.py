"""Syntax and source-file integrity only; never imports or executes experiments."""

import ast
import hashlib
import json
from pathlib import Path


def check():
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.rglob("*.py")
                   if "__pycache__" not in p.parts and "results" not in p.relative_to(root).parts)
    for path in files:
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=path.name)
        compile(text, path.name, "exec")
    manifest_path = root / "SOURCE_MANIFEST.json"
    checked = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, expected in manifest["files_sha256"].items():
            path = root / name
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError("Package source differs: " + name)
            checked += 1
    print(json.dumps(dict(status="static_checks_passed", python_files=len(files),
                          file_hashes_checked=checked, experiment_modules_executed=False,
                          training_run=False, forward_run=False, cuda_runtime_tested=False)))


if __name__ == "__main__":
    check()

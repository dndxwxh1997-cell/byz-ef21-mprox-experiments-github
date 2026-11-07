"""Check release source integrity and syntax without loading experiments."""

import ast
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    python_count = 0
    for name, expected in manifest["files_sha256"].items():
        path = (root / name).resolve()
        path.relative_to(root)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Source file differs from the release: " + name)
        if path.suffix == ".py":
            source = data.decode("utf-8-sig")
            ast.parse(source, filename=name)
            compile(source, name, "exec")
            python_count += 1
    print(json.dumps(dict(files_checked=len(manifest["files_sha256"]),
                          python_files_checked=python_count,
                          source_integrity="passed", syntax="passed",
                          experiment_modules_loaded=False)))


if __name__ == "__main__":
    main()

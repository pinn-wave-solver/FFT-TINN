"""Verify source provenance and Python syntax without importing JAX."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["sources"]:
        path = ROOT / entry["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Source checksum mismatch: " + entry["path"])
        compile(data.decode("utf-8-sig"), str(path), "exec")
        print("OK " + entry["path"])
    for path in [ROOT / "run_examples.py", Path(__file__)]:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    print("All source hashes and Python syntax checks passed.")


if __name__ == "__main__":
    main()

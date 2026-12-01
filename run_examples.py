"""Run the three archived examples with explicit reproduction settings."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "reproduction.json"

# Each example runs in its own process so JAX compilation and GPU allocations
# are released before the next example. The original source files are unedited.
WORKER = r'''
import json
import runpy
import sys

namespace = runpy.run_path(sys.argv[1], run_name="__main__")
np = namespace["np"]
exact = np.asarray(namespace["exact_test"])
pred = np.asarray(namespace["model"].apply(
    {"params": namespace["params"]}, namespace["xt_test"]
)).reshape(exact.shape)
error = pred - exact
pointwise_error = (np.sqrt(np.sum(error ** 2, axis=-1))
                   if namespace["OUTPUT_DIM"] == 2 else np.abs(error))
params = namespace["params"]
optimized = [key for key in params
             if key not in ("time_raw_freq", "space_raw_k")]
metrics = {
    "example": sys.argv[2],
    "relative_l2": float(namespace["final_rel"]),
    "absolute_linf": float(pointwise_error.max()),
    "optimized_parameters": sum(int(np.size(np.asarray(params[key])))
                                for key in optimized),
    "test_shape": list(exact.shape),
    "plot_time": float(namespace["T_FINAL"]) / 2,
}
print("REPRODUCTION_METRICS " + json.dumps(metrics), flush=True)
'''


def verify_sources():
    """Check that the scientific scripts match the archived source hashes."""
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["sources"]:
        path = ROOT / entry["path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError("Source checksum mismatch: " + entry["path"])


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def build_environment(config, example, adam_epochs=None, lm_epochs=None, backend="auto"):
    changes = dict(config["common"])
    changes.update(example["environment"])
    if adam_epochs is not None:
        changes["ADAM_EPOCH"] = str(adam_epochs)
    if lm_epochs is not None:
        changes["LM_EPOCH"] = str(lm_epochs)
    if backend != "auto":
        changes["JAX_PLATFORMS"] = backend
    return changes


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=("1", "2", "3", "all"))
    parser.add_argument("--list", action="store_true", help="list the examples and exit")
    parser.add_argument("--dry-run", action="store_true", help="print the run plan without training")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--adam-epochs", type=nonnegative_int)
    parser.add_argument("--lm-epochs", type=positive_int,
                        help="at least 1; the DVWE post-training diagnostics expect an LM run")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    config = load_config()
    verify_sources()
    if args.list:
        for number, example in config["examples"].items():
            print(number + ": " + example["name"] + " (" +
                  str(example["optimized_parameters"]) + " optimized parameters)")
        return 0
    if args.example is None:
        parser.error("select 1, 2, 3, or all; alternatively use --list")

    selected = list(config["examples"]) if args.example == "all" else [args.example]
    output_root = args.output_root.expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for number in selected:
        example = config["examples"][number]
        changes = build_environment(config, example, args.adam_epochs,
                                    args.lm_epochs, args.backend)
        script = (ROOT / example["script"]).resolve()
        output = output_root / ("example" + number + "_" + example["name"]) / (
            stamp + "_" + uuid.uuid4().hex[:8])
        command = [sys.executable, "-c", WORKER, str(script), number]
        print(json.dumps({"example": number, "script": str(script),
                          "output_directory": str(output),
                          "settings": changes}, indent=2), flush=True)
        if args.dry_run:
            continue
        output.mkdir(parents=True, exist_ok=False)
        environment = os.environ.copy()
        environment.update(changes)
        subprocess.run(command, cwd=str(output), env=environment, check=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
    except KeyboardInterrupt:
        raise SystemExit(130)

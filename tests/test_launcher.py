"""Checks for reproduction settings and the extra error-reporting wrapper."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("launcher", ROOT / "run_examples.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_dry_run_requires_no_training_and_creates_no_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "not-created"
            result = subprocess.run(
                [sys.executable, str(ROOT / "run_examples.py"), "3", "--dry-run",
                 "--output-root", str(output)],
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(result.stdout)
            self.assertEqual(plan["settings"]["DVWE_FREQ_MULTIPLIER"], "6")
            self.assertEqual(plan["settings"]["PROBLEM"], "dvwe42")
            self.assertEqual(plan["settings"]["ADAM_EPOCH"], "2000")
            self.assertEqual(plan["settings"]["LM_EPOCH"], "1000")
            self.assertFalse(output.exists())

    def test_failure_stops_sequential_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            failure = subprocess.CalledProcessError(7, ["python", "example"])
            with mock.patch.object(launcher.subprocess, "run", side_effect=failure) as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(subprocess.CalledProcessError):
                        launcher.main(["all", "--output-root", tmp])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)

    def metrics_from_worker(self, output_dimension, error):
        exact = np.array([[1., 2.], [3., 4.]])
        prediction = exact + np.asarray(error)

        class Model:
            def apply(self, variables, points):
                return prediction

        namespace = {
            "np": np, "exact_test": exact, "model": Model(),
            "params": {"weights": np.zeros(2), "time_raw_freq": np.zeros(1),
                       "space_raw_k": np.zeros(2)},
            "xt_test": np.zeros((2, 3)), "OUTPUT_DIM": output_dimension,
            "final_rel": .5, "T_FINAL": 1.,
        }
        stream = io.StringIO()
        with mock.patch("runpy.run_path", return_value=namespace):
            with mock.patch.object(sys, "argv", ["worker", "example.py", "1"]):
                with contextlib.redirect_stdout(stream):
                    exec(launcher.WORKER, {"__name__": "__main__"})
        return json.loads(stream.getvalue().split(" ", 1)[1])

    def test_complex_linf_uses_modulus(self):
        metrics = self.metrics_from_worker(2, [[3., 4.], [0., 2.]])
        self.assertEqual(metrics["absolute_linf"], 5.)
        self.assertEqual(metrics["optimized_parameters"], 2)

    def test_scalar_linf_uses_pointwise_absolute_error(self):
        metrics = self.metrics_from_worker(1, [[3., 4.], [1., -5.]])
        self.assertEqual(metrics["absolute_linf"], 5.)

    def test_zero_lm_steps_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                launcher.main(["3", "--lm-epochs", "0", "--dry-run"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

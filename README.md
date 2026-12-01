## Installation

Use Python 3.12 or newer. The core versions used for the reference runs are
JAX 0.12.1, Flax 0.12.12, Optax 0.2.9, NumPy 2.5.5, and Matplotlib 3.11.2.
The requirements also pin the matching JAXlib version. The reference training
runs used an NVIDIA GeForce RTX 3080 with 10 GB of GPU memory and 64-bit JAX
arithmetic.

For a Linux machine with an NVIDIA GPU and a compatible driver:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda12.txt
python -c "import jax; print(jax.devices())"
```

For a CPU installation, use `python -m pip install -r requirements.txt`
instead. Full training can take substantially longer on a CPU. For other
platforms and CUDA configurations, follow the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
The pinned [JAX](https://pypi.org/project/jax/0.12.1/),
[Flax](https://pypi.org/project/flax/0.12.12/),
[Optax](https://pypi.org/project/optax/0.2.9/),
[NumPy](https://pypi.org/project/numpy/2.5.5/), and
[Matplotlib](https://pypi.org/project/matplotlib/3.11.2/) releases are available
from PyPI.

## Reproduce the examples

Run these commands from the repository root:

```bash
# Inspect the examples and settings without importing JAX or training.
python run_examples.py --list
python run_examples.py all --dry-run

# Train one example.
python run_examples.py 1
python run_examples.py 2
python run_examples.py 3

# Train all examples sequentially, in separate Python processes.
python run_examples.py all
```

Add `--backend cuda` to require the CUDA backend, or `--backend cpu` to use a
CPU. The default keeps JAX's normal backend selection. Set `--output-root PATH`
to select another output location.

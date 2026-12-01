## 环境

使用 Python 3.12 或以上版本。Linux NVIDIA GPU 环境安装：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda12.txt
python -c "import jax; print(jax.devices())"
```

CPU 环境改为安装 `requirements.txt`。Windows GPU 运行方式请参阅
[JAX 官方安装说明](https://docs.jax.dev/en/latest/installation.html)。

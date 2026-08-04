"""用户脚本共用的 Python 环境检查；这里只使用标准库。"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def ensure_torch_python(script_path: str | Path) -> None:
    """当前 Python 没有 PyTorch 时，用本机已有 Miniconda 环境重启脚本。"""

    if importlib.util.find_spec("torch") is not None:
        return
    fallback = Path(r"C:\ProgramData\miniconda3\python.exe")
    if fallback.is_file() and Path(sys.executable).resolve() != fallback.resolve():
        print("当前 Python 没有 PyTorch，正在自动改用 Miniconda Python。", flush=True)
        result = subprocess.run([str(fallback), str(Path(script_path).resolve())], check=False)
        raise SystemExit(result.returncode)
    raise SystemExit(
        "没有找到 PyTorch。请在编辑器中选择 Python 解释器："
        r"C:\ProgramData\miniconda3\python.exe"
    )

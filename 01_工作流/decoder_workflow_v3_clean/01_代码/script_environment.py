"""用户脚本共用的 CUDA Python 环境选择；这里只使用标准库。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


CUDA_PYTHON_CANDIDATES = (
    Path(r"C:\Users\23\.conda\envs\ToRCWA\python.exe"),
)


def _current_cuda_status() -> tuple[bool, str]:
    """返回当前 Python 是否能实际调用 CUDA，以及便于初学者阅读的原因。"""

    try:
        import torch
    except Exception as error:
        return False, f"无法导入 PyTorch：{error}"
    if not torch.cuda.is_available():
        return False, f"PyTorch {torch.__version__} 不能使用 CUDA"
    return True, f"PyTorch {torch.__version__} / {torch.cuda.get_device_name(0)}"


def _probe_cuda_python(python_path: Path) -> tuple[bool, str]:
    """在独立进程中检查候选解释器，避免把 CPU 版 PyTorch 当成可训练环境。"""

    if not python_path.is_file():
        return False, "文件不存在"
    probe = (
        "import torch; "
        "assert torch.cuda.is_available(), f'PyTorch {torch.__version__} 不能使用 CUDA'; "
        "print(f'PyTorch {torch.__version__} / {torch.cuda.get_device_name(0)}')"
    )
    result = subprocess.run(
        [str(python_path), "-c", probe],
        text=True,
        capture_output=True,
        check=False,
    )
    message = (result.stdout or result.stderr).strip()
    return result.returncode == 0, message or f"检查退出码 {result.returncode}"


def ensure_cuda_torch_python(script_path: str | Path) -> None:
    """保证编号脚本运行在 CUDA PyTorch 中，必要时自动重启原脚本。"""

    available, current_message = _current_cuda_status()
    if available:
        return

    current_python = Path(sys.executable).resolve()
    checked = [f"当前解释器 {current_python}：{current_message}"]
    for candidate in CUDA_PYTHON_CANDIDATES:
        resolved = candidate.resolve()
        if resolved == current_python:
            continue
        candidate_available, candidate_message = _probe_cuda_python(resolved)
        checked.append(f"候选解释器 {resolved}：{candidate_message}")
        if candidate_available:
            print(f"当前 Python 不能使用 CUDA，正在自动改用：{resolved}", flush=True)
            command = [str(resolved), str(Path(script_path).resolve()), *sys.argv[1:]]
            result = subprocess.run(command, check=False)
            raise SystemExit(result.returncode)

    details = "\n".join(f"- {item}" for item in checked)
    raise SystemExit(f"没有找到可使用 CUDA 的 PyTorch 环境。检查结果：\n{details}")

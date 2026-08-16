"""启动或续训 V9 第10项；只读取 V9 自己的 last.pt。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v9.training import run_training  # noqa: E402


def load_settings():
    spec = importlib.util.spec_from_file_location("v9_settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.validate_user_settings()
    return module


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("V9 本地训练需要 CUDA")
    settings = load_settings()
    row = settings.experiment_row()
    print(f"GPU：{torch.cuda.get_device_name(0)}", flush=True)
    print(f"任务：{row['model_identity']}，micro/effective={row['micro_batch_size']}/{row['effective_batch_size']}", flush=True)
    print(f"结果根目录：{settings.RESULT_ROOT}", flush=True)
    run_training(row)


if __name__ == "__main__":
    main()


"""按 V9_ABLATION_INDEX 启动或续训唯一对应的 V9 消融。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9.experiment import selected_experiment  # noqa: E402
from decoder_v9.training import run_training  # noqa: E402


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("V9 消融正式训练需要 CUDA")
    row = selected_experiment()
    print(f"GPU：{torch.cuda.get_device_name(0)}", flush=True)
    print(f"数组任务：{row['variant']} -> {row['model_identity']}", flush=True)
    print(f"Loss C，micro/effective={row['micro_batch_size']}/{row['effective_batch_size']}", flush=True)
    run_training(row)


if __name__ == "__main__":
    main()

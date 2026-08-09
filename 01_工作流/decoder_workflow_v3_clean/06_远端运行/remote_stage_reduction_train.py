"""exp005 的5阶段和7阶段双消融 Slurm 内部入口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.experiment import stage_reduction_rows
from decoder_v3.training import run_training


def main() -> None:
    """把数组编号映射到5阶段或7阶段任务，并调用统一训练函数。"""
    raw_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw_index is None:
        raise RuntimeError("本文件只能由 Slurm 数组任务调用")
    index = int(raw_index)
    experiments = stage_reduction_rows()
    if not 0 <= index < len(experiments):
        raise IndexError(f"任务编号必须为0到{len(experiments) - 1}，当前为{index}")
    experiment = experiments[index]
    print(
        f"Exp005 阶段缩减 {index + 1}/{len(experiments)}："
        f"{experiment['model']}，seed={experiment['seed']}"
    )
    run_training(experiment)


if __name__ == "__main__":
    main()

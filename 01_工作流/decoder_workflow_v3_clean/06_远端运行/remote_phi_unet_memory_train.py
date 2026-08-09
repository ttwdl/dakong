"""exp008 的5/7阶段 Phi 条件单窗口模型 Slurm 数组入口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.experiment import phi_unet_memory_rows
from decoder_v3.training import run_training


def main() -> None:
    raw_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw_index is None:
        raise RuntimeError("本文件只能由 Slurm 数组任务调用")
    index = int(raw_index)
    experiments = phi_unet_memory_rows()
    if not 0 <= index < len(experiments):
        raise IndexError(f"任务编号必须为0到{len(experiments) - 1}，当前为{index}")
    experiment = experiments[index]
    print(
        f"Phi 条件单窗口候选 {index + 1}/{len(experiments)}："
        f"exp={experiment['experiment_version']}，model={experiment['model']}，"
        f"seed={experiment['seed']}",
        flush=True,
    )
    run_training(experiment)


if __name__ == "__main__":
    main()

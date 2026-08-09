"""Slurm 数组任务的内部入口。

用户不需要修改本文件。Slurm 自动提供 ``SLURM_ARRAY_TASK_ID``，脚本把它映射到
``00_实验设置.py`` 中的三个种子，然后调用与本地入口相同的训练函数。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.experiment import experiment_rows
from decoder_v3.training import run_training


def main() -> None:
    """把 Slurm 数组编号映射到当前模型的一个种子并调用统一训练入口。

    输入来自环境变量 ``SLURM_ARRAY_TASK_ID``；实验行来自
    ``00_实验设置.py`` 的 ``SELECTED_MODEL`` 和 ``ALL_SEEDS``。函数不另建训练
    逻辑，输出目录与本地运行完全相同。数组范围必须与实验行数量一致。
    """
    raw_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw_index is None:
        raise RuntimeError("本文件只由 Slurm 数组任务调用，当前缺少 SLURM_ARRAY_TASK_ID")
    index = int(raw_index)
    experiments = experiment_rows()
    if not 0 <= index < len(experiments):
        raise IndexError(f"SLURM_ARRAY_TASK_ID 必须为 0 到 {len(experiments) - 1}，当前为 {index}")
    experiment = experiments[index]
    print(f"Slurm 实验 {index + 1}/{len(experiments)}：{experiment['model']}，seed={experiment['seed']}")
    run_training(experiment)


if __name__ == "__main__":
    main()

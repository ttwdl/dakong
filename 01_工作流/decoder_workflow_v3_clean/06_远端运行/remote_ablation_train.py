"""exp003 消融的 Slurm 内部入口。

用户不需要直接运行本文件。Slurm 数组编号依次映射到两个单变量消融和
同时关闭两项增强的消融，所有任务使用同一个随机种子。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.experiment import ablation_rows
from decoder_v3.training import run_training


def main() -> None:
    """把 Slurm 数组编号映射为一个消融任务并运行统一训练入口。"""
    raw_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw_index is None:
        raise RuntimeError("本文件只能由 Slurm 数组任务调用")
    index = int(raw_index)
    experiments = ablation_rows()
    if not 0 <= index < len(experiments):
        raise IndexError(f"任务编号必须为 0 到 {len(experiments) - 1}，当前为 {index}")
    experiment = experiments[index]
    print(
        f"Exp003 消融 {index + 1}/{len(experiments)}："
        f"{experiment['model']}，seed={experiment['seed']}"
    )
    run_training(experiment)


if __name__ == "__main__":
    main()

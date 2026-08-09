"""第 12 步：依次训练 exp008 的5/7阶段 Phi 条件单窗口模型。"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

from decoder_v3.experiment import phi_unet_memory_rows
from decoder_v3.training import run_training


def main() -> None:
    for index, experiment in enumerate(phi_unet_memory_rows(), start=1):
        print(
            f"[{index}/2] exp008：{experiment['model']}，seed={experiment['seed']}",
            flush=True,
        )
        print(f"完成：{run_training(experiment)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n训练没有开始或已经安全停止：{error}")
        raise SystemExit(1)

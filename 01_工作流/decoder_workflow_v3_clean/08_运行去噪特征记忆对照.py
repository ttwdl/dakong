"""第 08 步：依次训练 exp006 的5阶段和7阶段去噪特征记忆模型。

直接在编辑器中打开并点击“运行”，不需要手敲命令。为保护当前 exp005 实验，
只有 exp005 的5阶段和7阶段都已经生成 ``final_summary.json`` 时，本脚本才允许
启动 exp006。exp006 使用独立模型名和结果目录，不会读取或覆盖 exp005 checkpoint。
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import torch


EXP005_REQUIRED_SUMMARIES = (
    PROJECT_ROOT
    / "05_结果/0.1.0/exp005/maun_x_5stage_no_attention_no_late_supervision"
    / "seed20260729/final_summary.json",
    PROJECT_ROOT
    / "05_结果/0.1.0/exp005/maun_x_7stage_no_attention_no_late_supervision"
    / "seed20260729/final_summary.json",
)


def main() -> None:
    missing = [path for path in EXP005_REQUIRED_SUMMARIES if not path.is_file()]
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(
            "exp005 的论文结构5/7阶段对照还没有全部自然完成。为了避免抢占正在训练的"
            f" RTX 4090，本脚本没有启动 exp006。\n缺少：\n{missing_text}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；尚未创建任何 exp006 训练结果。")

    from decoder_v3.experiment import denoiser_memory_rows
    from decoder_v3.training import run_training

    experiments = denoiser_memory_rows()
    print("exp005 已全部完成；开始独立的 exp006 去噪特征记忆对照。")
    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{len(experiments)}] 模型={experiment['model']}，"
            f"阶段数={'5' if '5stage' in experiment['model'] else '7'}，"
            f"seed={experiment['seed']}"
        )
        result = run_training(experiment)
        print(f"完成：{result}")
    print("exp006 的5阶段和7阶段训练全部完成。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n训练没有开始或已经安全停止：{error}")
        raise SystemExit(1)

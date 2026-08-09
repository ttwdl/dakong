"""第 10 步：依次训练 exp007 的5阶段和7阶段无动量模型。

直接打开并点击“运行”。脚本要求 exp005 的5/7阶段基线都已自然完成，并检查没有
其他已知 V3 Clean 训练入口正在运行。exp007 使用独立目录，不读取或覆盖 exp005、
exp006 checkpoint。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import psutil
import torch


EXP005_REQUIRED_SUMMARIES = (
    PROJECT_ROOT
    / "05_结果/0.1.0/exp005/maun_x_5stage_no_attention_no_late_supervision"
    / "seed20260729/final_summary.json",
    PROJECT_ROOT
    / "05_结果/0.1.0/exp005/maun_x_7stage_no_attention_no_late_supervision"
    / "seed20260729/final_summary.json",
)

TRAINING_COMMAND_HINTS = (
    ".codex-tmp-run-local-stage",
    ".codex-tmp-chain-stage",
    "02_运行训练.py",
    "08_运行去噪特征记忆对照.py",
    "remote_stage_reduction_train.py",
    "remote_train.py",
)


def active_training_processes() -> list[str]:
    """只读列出其他已知训练入口，避免两组实验同时抢占本机GPU。"""

    current_pid = os.getpid()
    active = []
    for process in psutil.process_iter(("pid", "name", "cmdline")):
        try:
            if process.info["pid"] == current_pid:
                continue
            command = " ".join(process.info.get("cmdline") or ())
            if any(hint in command for hint in TRAINING_COMMAND_HINTS):
                active.append(f"PID={process.info['pid']} {command}")
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return active


def main() -> None:
    missing = [path for path in EXP005_REQUIRED_SUMMARIES if not path.is_file()]
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(
            "exp005 的5/7阶段基线还没有全部自然完成，因此不会启动 exp007。"
            f"\n缺少：\n{missing_text}"
        )

    active = active_training_processes()
    if active:
        active_text = "\n".join(f"  - {item}" for item in active)
        raise RuntimeError(
            "检测到其他 V3 Clean 训练入口，避免共享 GPU，本脚本没有启动。"
            f"\n当前入口：\n{active_text}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；尚未创建任何 exp007 训练结果。")

    from decoder_v3.experiment import denoiser_memory_no_momentum_rows
    from decoder_v3.training import run_training

    experiments = denoiser_memory_no_momentum_rows()
    print("开始独立的 exp007：去噪隐藏特征记忆 + 无动量。")
    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{len(experiments)}] 模型={experiment['model']}，"
            f"阶段数={'5' if '5stage' in experiment['model'] else '7'}，"
            f"seed={experiment['seed']}"
        )
        result = run_training(experiment)
        print(f"完成：{result}")
    print("exp007 的5阶段和7阶段训练全部完成。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n训练没有开始或已经安全停止：{error}")
        raise SystemExit(1)

"""第 02 步：运行 ``00_实验设置.py`` 中选定的一项正式训练。

读取：数据缓存、标定 release、运行配置和实验设置。
写入：``05_结果/项目版本/实验版本/模型/seed`` 下的 checkpoint、best.pt、日志和最终汇总。
不会修改：场景缓存、标定 release、模型源码和运行配置。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import torch


def run_one(seed: int) -> None:
    print("[1/4] 读取并检查 00_实验设置.py")
    from decoder_v3.experiment import selected_experiment

    experiment = selected_experiment()
    experiment["seed"] = int(seed)
    print(
        f"      模型：{experiment['model']}，随机种子：{experiment['seed']}；"
        f"每次送入 GPU：{experiment['micro_batch_size']} 张，"
        f"累计 {experiment['effective_batch_size']} 张后更新一次"
    )
    print("[2/4] 检查 CUDA GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；尚未创建任何训练结果。请先运行 01_检查V3Clean.py。")
    print("[3/4] 加载固定标定、数据和模型")
    from decoder_v3.training import run_training

    print("[4/4] 开始训练；同一实验版本已有 checkpoint 时会自动续训")
    result = run_training(experiment)
    print(f"训练流程完成：{result}")


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 Clean 自动运行当前模型的三个正式种子")
    parser.add_argument("--seed", type=int, help="内部参数：只运行一个种子")
    args = parser.parse_args()
    if args.seed is not None:
        run_one(args.seed)
        return

    from decoder_v3.experiment import load_user_settings

    settings = load_user_settings()
    seeds = tuple(int(seed) for seed in settings.ALL_SEEDS)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpu_ids = tuple(item.strip() for item in visible.split(",") if item.strip()) if visible else tuple(str(i) for i in range(torch.cuda.device_count()))
    if not gpu_ids:
        raise RuntimeError("没有可用 CUDA GPU；请先运行 01_检查V3Clean.py。")
    print(f"当前模型：{settings.SELECTED_MODEL}；将运行种子：{seeds}")
    print(f"可见 GPU：{gpu_ids}；每张 GPU 最多运行一个种子。")
    for start in range(0, len(seeds), len(gpu_ids)):
        processes = []
        batch_seeds = seeds[start:start + len(gpu_ids)]
        for gpu_id, seed in zip(gpu_ids, batch_seeds):
            child_env = os.environ.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = gpu_id
            print(f"启动 seed{seed} -> GPU {gpu_id}")
            processes.append(subprocess.Popen([sys.executable, str(Path(__file__)), "--seed", str(seed)], env=child_env))
        return_codes = [process.wait() for process in processes]
        failures = [code for code in return_codes if code != 0]
        if failures:
            raise RuntimeError(f"本批训练有 {len(failures)} 个种子失败，已保留已有 checkpoint。")
    print("当前模型的全部种子训练完成。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n训练没有开始或已经安全停止：{error}")
        raise SystemExit(1)

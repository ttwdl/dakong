"""第 02 步：运行 ``00_实验设置.py`` 中选定的一项正式训练。

读取：数据缓存、固定标定 release、冻结协议和实验设置。
写入：``05_结果/formal_main`` 下的 checkpoint、best.pt、日志和最终汇总。
不会修改：场景缓存、标定 release、模型源码和冻结协议。
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_torch_python

ensure_torch_python(__file__)

import torch


def main() -> None:
    print("[1/4] 读取并检查 00_实验设置.py")
    from decoder_v3.experiment import selected_experiment

    experiment = selected_experiment()
    print(f"      模型：{experiment['model']}，随机种子：{experiment['seed']}")
    print("[2/4] 检查 CUDA GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；尚未创建任何训练结果。请把项目上传到 GPU 服务器运行。")
    print("[3/4] 加载固定标定、数据和模型")
    from decoder_v3.training import run_training

    print("[4/4] 开始训练；已有兼容 checkpoint 时会自动严格续训")
    result = run_training(experiment)
    print(f"训练流程完成：{result}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n训练没有开始或已经安全停止：{error}")
        raise SystemExit(1)

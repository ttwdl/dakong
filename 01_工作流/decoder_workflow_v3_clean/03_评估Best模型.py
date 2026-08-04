"""第 03 步：评估 ``00_实验设置.py`` 中指定的模型和 best.pt。

脚本只读取 checkpoint 和固定正式验证块，结果写入 ``05_结果/manual_evaluation``。
它不会继续训练，也不会修改 checkpoint。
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
    print("[1/4] 读取实验设置")
    from decoder_v3.experiment import load_user_settings

    settings = load_user_settings()
    checkpoint = Path(settings.CHECKPOINT_PATH).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到 CHECKPOINT_PATH：{checkpoint}\n请先在 00_实验设置.py 中修改路径。")
    print("[2/4] 检查 CUDA GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("正式评估需要 CUDA GPU；尚未写入任何评估结果。")
    print("[3/4] 严格加载模型权重和固定验证块")
    from decoder_v3.evaluation import evaluate_checkpoint

    print("[4/4] 计算并保存正式验证指标")
    output = evaluate_checkpoint(settings.SELECTED_MODEL, checkpoint)
    print(f"评估完成：{output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n评估没有开始或已经安全停止：{error}")
        raise SystemExit(1)

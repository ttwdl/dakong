"""点击运行后开始 V10 正式本地训练。请先确认 01-04 全部验收通过。"""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v10.training import run_training


def _settings():
    spec = importlib.util.spec_from_file_location("v10_settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    settings = _settings()
    print("即将开始 V10 本地训练；只会写入 V10/05_结果/local_single。")
    result = run_training(settings)
    print(f"固定轮数已结束，结果位于：{result}")
    print("注意：训练结束不等于达到收敛门槛，也不等于科研结论成立。")


if __name__ == "__main__":
    main()

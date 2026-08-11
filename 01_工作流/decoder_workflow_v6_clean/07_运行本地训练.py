"""运行用户在05设置中选定的一个 V6 正式本地任务。当前不会自动启动。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v6.training import run_training  # noqa: E402


def load_settings():
    path = ROOT / "05_本地训练设置.py"
    specification = importlib.util.spec_from_file_location("v6_local_settings_entry", path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"无法读取设置：{path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.validate_user_settings()
    return module


def main() -> None:
    settings = load_settings()
    experiment = settings.experiment_dict()
    if not settings.START_TRAINING:
        print(f"当前选择：{settings.ACTIVE_EXPERIMENT_ID}")
        print("训练尚未启动。确定模型后，把05设置中的 START_TRAINING 改为 True，再运行本脚本。")
        return
    run_training(experiment)


if __name__ == "__main__":
    main()

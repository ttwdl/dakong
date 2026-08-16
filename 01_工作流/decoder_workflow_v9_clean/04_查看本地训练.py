"""只读查看 V9 训练完成标记、checkpoint 和 TensorBoard 更新时间。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_settings():
    spec = importlib.util.spec_from_file_location("v9_settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.validate_user_settings()
    return module


def main() -> None:
    settings = load_settings()
    row = settings.experiment_row()
    run = Path(settings.RESULT_ROOT) / settings.EXPERIMENT_VERSION / settings.MODEL_IDENTITY / f"seed{settings.SEED}" / "none"
    if not run.is_dir():
        run = Path(settings.RESULT_ROOT) / settings.EXPERIMENT_VERSION / settings.MODEL_IDENTITY / f"seed{settings.SEED}"
    print(f"V9结果目录：{run}")
    if not run.is_dir():
        print("尚未开始训练。")
        return
    for name in ("effective_configuration.json", "training_completed.json", "last.pt", "best.pt"):
        path = run / name
        if path.exists():
            print(f"{name}: {path.stat().st_size} bytes, {path.stat().st_mtime}")
    completed = run / "training_completed.json"
    if completed.is_file():
        payload = json.loads(completed.read_text(encoding="utf-8"))
        print(json.dumps(payload.get("training", payload), ensure_ascii=False, indent=2))
    else:
        print("固定轮数尚未完成；不要把当前 checkpoint 当作收敛结论。")


if __name__ == "__main__":
    main()


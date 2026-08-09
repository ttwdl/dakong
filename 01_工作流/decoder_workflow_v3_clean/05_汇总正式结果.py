"""第 05 步：汇总当前版本目录中已经完成的训练结果。"""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)


def main() -> None:
    print("[1/3] 读取 00_实验设置.py 中的结果目录")
    from decoder_v3.evaluation import summarize_main
    from decoder_v3.experiment import load_user_settings

    settings = load_user_settings()
    result_root = (
        Path(settings.RESULT_ROOT).resolve()
        / settings.PROJECT_VERSION
        / settings.EXPERIMENT_VERSION
    )
    print("[2/3] 读取版本号目录下的 final_summary.json")
    summary = summarize_main(result_root)
    output = result_root / "正式结果汇总.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] 汇总完成：{output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n汇总没有完成：{error}")
        raise SystemExit(1)

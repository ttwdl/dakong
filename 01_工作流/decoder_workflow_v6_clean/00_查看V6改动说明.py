"""第0步：只读显示 V6 的四实验配置和文档入口。"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "01_配置" / "v6_four_models.json"


def main() -> None:
    contract = json.loads(CONFIG.read_text(encoding="utf-8"))
    print("V6 Clean 1.0.0：本轮只生成和检查模型，不训练、不上传远端。")
    print("\n四个实验身份：")
    for name, item in contract["experiments"].items():
        print(f"  {name}: {item['stages']}阶段，{item['noise_identity']}")
    print("\n建议阅读：")
    for name in (
        "V6轻量化模型完整结构.md",
        "V5到V6逐项改动说明.md",
        "V6四实验身份说明.md",
        "V6空间与光谱窗口解释.md",
    ):
        print(f"  {ROOT / '02_文档' / name}")


if __name__ == "__main__":
    main()

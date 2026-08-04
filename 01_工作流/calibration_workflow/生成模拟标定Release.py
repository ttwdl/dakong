"""根据 ``标定设置.py`` 生成一份新的、不可覆盖的模拟标定 release。

读取：标定设置和 ``02_标定输入`` 中的 K16 基础响应。
写入：``03_输出/<NEW_RELEASE_NAME>`` 下的六个 release 文件。
不会修改：已有 release、V3 模型、训练配置和实验结果。
"""

from __future__ import annotations

import sys
from pathlib import Path


WORKFLOW_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKFLOW_ROOT))
sys.path.insert(0, str(WORKFLOW_ROOT / "01_代码"))


def main() -> None:
    print("[1/4] 读取并检查 标定设置.py")
    from 标定设置 import calibration_config, release_directory

    config = calibration_config()
    output = release_directory()
    print(f"      新 release：{output}")
    print("[2/4] 读取 K16 基础响应并构造 512x512 理想周期")
    from generate_release import generate_release

    print("[3/4] 加入制造变化、坏点并写入六个文件")
    generated = generate_release(config, output)
    print("[4/4] 生成完成；请运行 检查标定Release.py")
    print(f"      {generated}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n标定 release 没有生成：{error}")
        raise SystemExit(1)

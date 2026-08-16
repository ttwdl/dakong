"""直接启动 V9 本地 TensorBoard；不读取旧 V6/V7 日志。"""

from __future__ import annotations

import importlib.util
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_settings():
    spec = importlib.util.spec_from_file_location("v9_settings", ROOT / "00_实验设置.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("无法读取 00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_user_settings()
    return module


def find_run_directory(settings) -> Path:
    base = (
        Path(settings.RESULT_ROOT)
        / settings.EXPERIMENT_VERSION
        / settings.MODEL_IDENTITY
        / f"seed{settings.SEED}"
    )
    candidates = [base / "none", base]
    for candidate in candidates:
        if (candidate / "tensorboard").is_dir():
            return candidate
    return candidates[0]


def choose_port(start: int = 6006) -> int:
    """优先使用标准端口；被占用时顺延到可用端口。"""
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("6006-6025 都被占用，请关闭已有 TensorBoard 后重试")


def main() -> None:
    settings = load_settings()
    run_directory = find_run_directory(settings)
    log_directory = run_directory / "tensorboard"
    if not log_directory.is_dir():
        print("还没有找到 TensorBoard 日志。请先运行 03_训练第十项.py。")
        print(f"预期日志目录：{log_directory}")
        return

    executable = shutil.which("tensorboard")
    if executable is None:
        print("当前 Python 环境没有找到 tensorboard 命令。")
        print("请在该环境安装 requirements.txt 后，再重新运行本脚本。")
        return

    address = "127.0.0.1"
    port = str(choose_port())
    command = [
        executable,
        "--logdir",
        str(log_directory),
        "--host",
        address,
        "--port",
        port,
        "--reload_interval",
        "5",
    ]
    print(f"TensorBoard 日志：{log_directory}")
    print(f"浏览器地址：http://{address}:{port}")
    print("关闭本窗口会停止 TensorBoard。")
    process = subprocess.Popen(command, cwd=str(ROOT))
    try:
        time.sleep(2.0)
        webbrowser.open(f"http://{address}:{port}")
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=5)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"启动 TensorBoard 失败：{error}", file=sys.stderr)
        raise

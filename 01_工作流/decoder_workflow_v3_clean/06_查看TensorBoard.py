"""第 06 步（可选）：启动并打开本机训练进度页面。

使用方法：在编辑器中打开本文件，点击“运行”即可，不需要手敲命令。
脚本只读取 ``05_结果`` 中的 TensorBoard 日志，不会修改训练或 checkpoint。
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
LOG_DIRECTORY = PROJECT_ROOT / "05_结果"
HOST = "127.0.0.1"
PORT = 6006
URL = f"http://{HOST}:{PORT}/"

sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python  # noqa: E402


def port_is_open() -> bool:
    """检查本机 TensorBoard 端口是否已经在监听。"""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(0.3)
        return connection.connect_ex((HOST, PORT)) == 0


def start_tensorboard() -> None:
    """在隐藏后台进程中启动 TensorBoard，并等待网页服务可访问。"""

    if not LOG_DIRECTORY.is_dir():
        raise FileNotFoundError(f"结果目录不存在：{LOG_DIRECTORY}。请先启动训练。")
    event_files = list(LOG_DIRECTORY.rglob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError("还没有 TensorBoard 日志。请先运行 02_运行训练.py。")

    creation_flags = 0
    if sys.platform == "win32":
        creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tensorboard.main",
            "--logdir",
            str(LOG_DIRECTORY),
            "--host",
            HOST,
            "--port",
            str(PORT),
        ],
        cwd=PROJECT_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
        close_fds=True,
    )
    for _ in range(30):
        if port_is_open():
            return
        time.sleep(0.2)
    raise RuntimeError("TensorBoard 启动超时。请确认 ToRCWA 环境已经安装 tensorboard。")


def main() -> None:
    """复用已有服务或启动新服务，然后用默认浏览器打开训练页面。"""

    ensure_cuda_torch_python(__file__)
    if port_is_open():
        print("TensorBoard 已经在运行，直接打开现有页面。")
    else:
        print("正在启动 TensorBoard……")
        start_tensorboard()
    print(f"训练进度页面：{URL}")
    if not webbrowser.open(URL):
        print("浏览器未自动打开，请点击上面的地址。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nTensorBoard 没有启动：{error}")
        raise SystemExit(1)

"""查看 V6 本地结果目录中的 TensorBoard 曲线。"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "03_检查报告" / "tensorboard_runtime"
PID_PATH = RUNTIME / "v6_tensorboard.pid"


def free_port() -> int:
    for port in range(6025, 6035):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("6025到6034端口都被占用")


def stop_previous() -> None:
    if not PID_PATH.is_file():
        return
    try:
        os.kill(int(PID_PATH.read_text(encoding="ascii")), signal.SIGTERM)
        time.sleep(1)
    except (ProcessLookupError, PermissionError, ValueError):
        pass
    PID_PATH.unlink(missing_ok=True)


def main() -> None:
    if not any((ROOT / "05_结果").rglob("events.out.tfevents*")):
        raise FileNotFoundError("V6 还没有 TensorBoard 事件文件；当前尚未启动训练")
    stop_previous()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    port = free_port()
    log_path = RUNTIME / "server.log"
    stream = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "tensorboard.main", "--logdir", str(ROOT / "05_结果"), "--port", str(port), "--host", "127.0.0.1"],
        cwd=ROOT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        stdout=stream,
        stderr=subprocess.STDOUT,
    )
    stream.close()
    PID_PATH.write_text(str(process.pid), encoding="ascii")
    time.sleep(2)
    if process.poll() is not None:
        raise RuntimeError(f"TensorBoard 启动失败：{log_path}")
    url = f"http://127.0.0.1:{port}/#timeseries"
    webbrowser.open(url)
    print(f"V6 TensorBoard：{url}")


if __name__ == "__main__":
    main()

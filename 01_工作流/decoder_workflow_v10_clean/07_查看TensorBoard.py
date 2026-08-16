"""点击运行：寻找最新 V10 event，选择空闲端口并启动本地 TensorBoard。"""
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def free_port(start: int = 6006) -> int:
    port = start
    while port < 6100:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                port += 1
    raise RuntimeError("6006-6099 没有可用端口")


def main():
    events = list((ROOT / "05_结果" / "local_single").glob("**/events.out.tfevents.*"))
    if not events:
        print("尚无 V10 TensorBoard event。只有运行 05_训练V10.py 后才会产生。")
        return
    latest = max(events, key=lambda path: path.stat().st_mtime)
    port = free_port()
    command = [sys.executable, "-m", "tensorboard.main", "--logdir", str(latest.parent),
               "--host", "127.0.0.1", "--port", str(port)]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(command, creationflags=creation_flags)
    print(f"V10 TensorBoard 已启动：http://127.0.0.1:{port}/")
    print(f"读取目录：{latest.parent}")
    print("本脚本不会停止或修改其他版本的 TensorBoard。")


if __name__ == "__main__": main()

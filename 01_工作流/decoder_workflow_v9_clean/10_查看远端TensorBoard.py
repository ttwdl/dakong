"""自动连接最近一次 V9 远端任务并在本机浏览器打开 TensorBoard。"""

from __future__ import annotations

import json
import shlex
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
STATE = ROOT / "07_远端运行" / "最近远端任务.json"


def ssh_executable() -> str:
    found = shutil.which("ssh")
    if found:
        return found
    fallback = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("找不到 Windows OpenSSH")


def choose_local_port() -> int:
    for port in range(6006, 6026):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("本机 6006-6025 端口都被占用")


def base_ssh(host: str) -> list[str]:
    return [
        ssh_executable(),
        "-i",
        str(KEY),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        host,
    ]


def main() -> None:
    if not STATE.is_file():
        print("还没有远端任务记录，请先运行 08_上传并提交远端.py。")
        return
    state = json.loads(STATE.read_text(encoding="utf-8"))
    host = str(state["host"])
    remote = str(state["remote_directory"])
    job_id = int(state["job_id"])
    log_root = f"{remote}/05_结果/remote_single"

    check = subprocess.run(
        base_ssh(host)
        + [
            f"find {shlex.quote(log_root)} -type f -name 'events.out.tfevents.*' "
            "-print -quit 2>/dev/null || true"
        ],
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    event_file = check.stdout.strip()
    if not event_file:
        print(f"任务 {job_id} 还没有生成 TensorBoard 日志。")
        print("当前任务仍在排队或尚未完成训练初始化，请稍后重新运行本脚本。")
        return

    local_port = choose_local_port()
    remote_port = 20000 + job_id % 20000
    remote_command = (
        "source \"$HOME/project/miniconda3_py310/etc/profile.d/conda.sh\"; "
        "conda activate decoder; "
        f"exec tensorboard --logdir {shlex.quote(log_root)} "
        f"--host 127.0.0.1 --port {remote_port} --reload_interval 10"
    )
    command = base_ssh(host)
    command[1:1] = ["-L", f"{local_port}:127.0.0.1:{remote_port}"]
    command.append(remote_command)

    url = f"http://127.0.0.1:{local_port}"
    print(f"远端日志：{log_root}")
    print(f"浏览器地址：{url}")
    print("保持本窗口开启；关闭窗口或按 Ctrl+C 会断开 TensorBoard。")
    process = subprocess.Popen(command, cwd=str(ROOT))
    try:
        time.sleep(3)
        if process.poll() is not None:
            raise RuntimeError("SSH 或远端 TensorBoard 启动失败")
        webbrowser.open(url)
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
        print(f"打开远端 TensorBoard 失败：{error}", file=sys.stderr)
        raise

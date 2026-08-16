"""只读查看最近一次 V9 Slurm 状态、日志、A100 预检和 checkpoint 进度。"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
HOST = "zhaoxiaona@swarm01.whu.edu.cn"
STATE = ROOT / "07_远端运行" / "最近远端任务.json"


def executable(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    fallback = Path(r"C:\Windows\System32\OpenSSH") / f"{name}.exe"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(f"找不到 {name}")


def ssh(remote_command: str) -> str:
    result = subprocess.run(
        [
            executable("ssh"),
            "-i",
            str(KEY),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            HOST,
            remote_command,
        ],
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    return result.stdout.strip()


def main() -> None:
    if not STATE.is_file():
        raise FileNotFoundError("还没有最近远端任务记录，请先运行08_上传并提交远端.py")
    state = json.loads(STATE.read_text(encoding="utf-8"))
    job_id = str(state["job_id"])
    remote = str(state["remote_directory"])
    quoted = shlex.quote(remote)

    queue = ssh(
        f"squeue -j {job_id} -h -o '%i|%T|%j|%M|%l|%R' || true; "
        f"sacct -j {job_id} -n -X -o JobID,State,Elapsed,Start,End,ExitCode 2>/dev/null || true"
    )
    logs = ssh(
        f"cd {quoted}; echo '[stdout]'; tail -n 40 05_结果/slurm/{job_id}.out 2>/dev/null || true; "
        f"echo '[stderr]'; tail -n 40 05_结果/slurm/{job_id}.err 2>/dev/null || true"
    )
    status = ssh(
        f"cd {quoted}; source 07_远端运行/activate_env.sh >/dev/null; "
        "python 07_远端运行/remote_status.py"
    )
    print("Slurm：")
    print(queue or "暂时没有队列或记账信息")
    print("\n日志：")
    print(logs or "日志尚未生成")
    print("\n训练进度：")
    print(status)


if __name__ == "__main__":
    main()

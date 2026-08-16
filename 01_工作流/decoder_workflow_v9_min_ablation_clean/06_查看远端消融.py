"""只读显示新增空间 Phi 数组的队列、日志和训练进度。"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
STATE = ROOT / "06_远端运行" / "最近远端任务_空间Phi消融.json"


def ssh_executable() -> str:
    found = shutil.which("ssh")
    fallback = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
    if found:
        return found
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("找不到 Windows OpenSSH")


def ssh(host: str, command: str) -> str:
    result = subprocess.run([
        ssh_executable(), "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        host, command,
    ], check=True, text=True, encoding="utf-8", errors="replace", capture_output=True)
    return result.stdout.strip()


def main() -> None:
    if not STATE.is_file():
        raise FileNotFoundError("还没有消融远端任务记录，请先运行05_上传并提交远端.py")
    state = json.loads(STATE.read_text(encoding="utf-8"))
    host, job_id = str(state["host"]), str(state["job_id"])
    remote = shlex.quote(str(state["remote_directory"]))
    queue = ssh(host,
        f"squeue -j {job_id} -h -o '%i|%T|%j|%M|%l|%N|%R' || true; "
        f"sacct -j {job_id} -n -X -o JobID,State,Elapsed,Start,End,ExitCode,AllocTRES 2>/dev/null || true")
    logs = ssh(host,
        f"cd {remote}; for i in 2 3; do echo \"[array $i stdout]\"; "
        f"tail -n 18 05_结果/slurm/{job_id}_${{i}}.out 2>/dev/null || true; "
        f"echo \"[array $i stderr]\"; tail -n 10 05_结果/slurm/{job_id}_${{i}}.err 2>/dev/null || true; done")
    status = ssh(host,
        f"cd {remote}; source 06_远端运行/activate_env.sh >/dev/null; python 06_远端运行/remote_status.py")
    print("Slurm：\n" + (queue or "尚无队列或记账信息"))
    print("\n日志：\n" + (logs or "日志尚未生成"))
    print("\n训练状态：\n" + status)


if __name__ == "__main__":
    main()

"""上传独立 V9 包、执行只读远端预检并提交一个 A100 单卡任务。"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
HOST = "zhaoxiaona@swarm01.whu.edu.cn"
REMOTE_BASE = "/project/zhaoxiaona/dadian/01_工作流"
ARCHIVE = ROOT / "07_远端运行" / "v9_full_attention_upload.tar.gz"
STATE = ROOT / "07_远端运行" / "最近远端任务.json"


def executable(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    fallback = Path(r"C:\Windows\System32\OpenSSH") / f"{name}.exe"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(f"找不到 {name}")


def run(command: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(
        command,
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
    )
    return result.stdout.strip() if capture else ""


def ssh_command(remote_command: str, *, capture: bool = False) -> str:
    return run(
        [
            executable("ssh"),
            "-i",
            str(KEY),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            HOST,
            remote_command,
        ],
        capture=capture,
    )


def main() -> None:
    if not KEY.is_file():
        raise FileNotFoundError(f"缺少 SSH 密钥：{KEY}")
    run([sys.executable, str(ROOT / "07_准备远端上传.py")])
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"上传包没有生成：{ARCHIVE}")

    active = ssh_command(
        "squeue -j 3129601_8 -h -o '%i|%T|%j|%M|%R' || true",
        capture=True,
    )
    print(f"现有作业只读状态：{active or '队列中未找到3129601_8'}", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    remote_directory = f"{REMOTE_BASE}/decoder_workflow_v9_full_attention_zerocharb_{stamp}"
    remote_archive = f"{remote_directory}/v9_full_attention_upload.tar.gz"
    quoted_directory = shlex.quote(remote_directory)
    ssh_command(f"mkdir -p {quoted_directory}")
    run(
        [
            executable("scp"),
            "-i",
            str(KEY),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            str(ARCHIVE),
            f"{HOST}:{remote_archive}",
        ]
    )
    ssh_command(
        f"tar -xzf {shlex.quote(remote_archive)} -C {quoted_directory} && "
        f"cd {quoted_directory} && bash 07_远端运行/login_precheck.sh"
    )
    submission = ssh_command(
        f"cd {quoted_directory} && mkdir -p 05_结果/slurm && "
        "sbatch 07_远端运行/train_v9_full_attention.sbatch",
        capture=True,
    )
    match = re.search(r"Submitted batch job\s+(\d+)", submission)
    if not match:
        raise RuntimeError(f"无法解析 sbatch 输出：{submission}")
    job_id = match.group(1)
    state = {
        "job_id": job_id,
        "host": HOST,
        "remote_directory": remote_directory,
        "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_identity": "v9_eleventh_strict_full121_softmax_slot16_qk_zerocharb",
        "experiment_version": "v9_eleventh_full121_softmax_slot16_qk_v6_lossc_zerocharb",
        "gpu_preflight": "skipped_by_user_request",
    }
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

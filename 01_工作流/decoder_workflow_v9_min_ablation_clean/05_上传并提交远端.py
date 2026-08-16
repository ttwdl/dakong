"""完成本地验收后，上传独立目录并只提交两个新增空间 Phi 消融。"""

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
PYTHON = Path(r"C:\Users\23\.conda\envs\TMM\python.exe")
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
HOST = "zhaoxiaona@swarm01.whu.edu.cn"
REMOTE_BASE = "/project/zhaoxiaona/dadian/01_工作流"
ARCHIVE = ROOT / "06_远端运行" / "v9_phi_factorial_additions_upload.tar.gz"
STATE = ROOT / "06_远端运行" / "最近远端任务_空间Phi消融.json"


def executable(name: str) -> str:
    found = shutil.which(name)
    fallback = Path(r"C:\Windows\System32\OpenSSH") / f"{name}.exe"
    if found:
        return found
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(f"找不到 {name}")


def run(command: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(command, check=True, text=True, encoding="utf-8", errors="replace", capture_output=capture)
    return result.stdout.strip() if capture else ""


def ssh(remote_command: str, *, capture: bool = False) -> str:
    return run([
        executable("ssh"), "-i", str(KEY), "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST, remote_command,
    ], capture=capture)


def main() -> None:
    if not PYTHON.is_file():
        raise FileNotFoundError(f"缺少本地 PyTorch 环境：{PYTHON}")
    if not KEY.is_file():
        raise FileNotFoundError(f"缺少 SSH 密钥：{KEY}")

    # 用户明确要求跳过真实 ICVL GPU 预检；这里只保留无正式结果的结构验收。
    run([str(PYTHON), str(ROOT / "01_验收最小消融.py")])
    run([str(PYTHON), str(ROOT / "04_准备远端上传.py")])

    queue_before = ssh(
        "squeue -u zhaoxiaona -h -o '%i|%T|%j|%M|%l|%R'; "
        "squeue -j 3138323,3138326 -h -o '%i|%T|%j|%M|%l|%R' || true",
        capture=True,
    )
    print("提交前只读队列：\n" + (queue_before or "当前队列为空"), flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    remote_directory = f"{REMOTE_BASE}/decoder_workflow_v9_phi_ablation_zerocharb_{stamp}"
    quoted = shlex.quote(remote_directory)
    remote_archive = f"{remote_directory}/{ARCHIVE.name}"
    ssh(f"mkdir -p {quoted}")
    run([
        executable("scp"), "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        str(ARCHIVE), f"{HOST}:{remote_archive}",
    ])
    login_precheck = ssh(
        f"tar -xzf {shlex.quote(remote_archive)} -C {quoted} && "
        f"cd {quoted} && bash 06_远端运行/login_precheck.sh",
        capture=True,
    )
    print("远端登录节点预检：\n" + login_precheck, flush=True)
    submission = ssh(
        f"cd {quoted} && mkdir -p 05_结果/slurm && "
        "sbatch --array=2-3%2 06_远端运行/train_v9_min_ablation.sbatch",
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
        "experiment_version": "v9_minimum_phi_factorial_slot16_v3_lossc_zerocharb",
        "array": {
            "2": "03_no_spatial_phi_qk",
            "3": "04_no_spatial_and_spectral_phi_qk",
        },
        "login_precheck": login_precheck,
        "queue_before_submission": queue_before,
        "gpu_preflight": "skipped_by_user_request",
    }
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

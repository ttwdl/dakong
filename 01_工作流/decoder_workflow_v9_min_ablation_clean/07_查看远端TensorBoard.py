"""持续同步完整基线和四个消融的 TensorBoard 事件并自动打开。

每30秒只更新发生增长的 ``events.out.tfevents.*``；不会下载任何 checkpoint。
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import webbrowser
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\23\.ssh\k16_v3_ed25519")
PYTHON = Path(r"C:\Users\23\.conda\envs\TMM\python.exe")
OLD_ABLATION_STATE = ROOT / "06_远端运行" / "最近远端任务.json"
PHI_ABLATION_STATE = ROOT / "06_远端运行" / "最近远端任务_空间Phi消融.json"
BASELINE_STATE = ROOT.parent / "decoder_workflow_v9_clean" / "07_远端运行" / "最近远端任务.json"
SNAPSHOT_ROOT = ROOT / "06_远端运行" / "远端TensorBoard快照"
LIVE_STATE = ROOT / "06_远端运行" / "TensorBoard持续同步状态.json"
SYNC_INTERVAL_SECONDS = 30


def executable(name: str) -> str:
    found = shutil.which(name)
    fallback = Path(r"C:\Windows\System32\OpenSSH") / f"{name}.exe"
    if found:
        return found
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(f"找不到 {name}")


def base_ssh(host: str) -> list[str]:
    return [executable("ssh"), "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", host]


def remote_events(host: str, root: str) -> list[tuple[str, int]]:
    result = subprocess.run(
        base_ssh(host) + [
            f"find '{root}' -type f -name 'events.out.tfevents.*' "
            "-printf '%p|%s\\n' 2>/dev/null || true"
        ],
        check=True, text=True, encoding="utf-8", errors="replace", capture_output=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip() or "|" not in line:
            continue
        path, size = line.rsplit("|", 1)
        rows.append((path, int(size)))
    return rows


def copy_event(host: str, remote_file: str, remote_size: int, destination: Path) -> bool:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / Path(remote_file).name
    if target.is_file() and target.stat().st_size == remote_size:
        return False
    temporary = target.with_name(target.name + ".downloading")
    subprocess.run([
        executable("scp"), "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        f"{host}:{remote_file}", str(temporary),
    ], check=True)
    temporary.replace(target)
    return True


def event_run_name(label: str, event: str) -> str | None:
    if label == "00_full_v9_baseline":
        return label
    for name in (
        "01_no_spectral_phi_qk",
        "02_no_spectral_branch",
        "03_no_spatial_phi_qk",
        "04_no_spatial_and_spectral_phi_qk",
    ):
        if name in event:
            return name
    return None


def sync_once(sources: list[tuple[str, str, str]], live_root: Path) -> tuple[dict, dict]:
    counts = {name: 0 for name in (
        "00_full_v9_baseline", "01_no_spectral_phi_qk", "02_no_spectral_branch",
        "03_no_spatial_phi_qk", "04_no_spatial_and_spectral_phi_qk",
    )}
    updated = {name: 0 for name in counts}
    for label, host, remote_root in sources:
        for event, size in remote_events(host, remote_root):
            run_name = event_run_name(label, event)
            if run_name is None:
                continue
            counts[run_name] += 1
            updated[run_name] += int(copy_event(host, event, size, live_root / run_name))
    return counts, updated


def choose_port() -> int:
    for port in range(6006, 6030):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("本机 6006-6029 端口均被占用")


def main() -> None:
    if not all(path.is_file() for path in (BASELINE_STATE, OLD_ABLATION_STATE, PHI_ABLATION_STATE)):
        raise FileNotFoundError("缺少基线、原光谱消融或新增空间Phi消融任务记录")
    baseline = json.loads(BASELINE_STATE.read_text(encoding="utf-8"))
    old_ablation = json.loads(OLD_ABLATION_STATE.read_text(encoding="utf-8"))
    phi_ablation = json.loads(PHI_ABLATION_STATE.read_text(encoding="utf-8"))
    live_root = SNAPSHOT_ROOT / (
        f"持续同步_Job_{baseline['job_id']}_{old_ablation['job_id']}_{phi_ablation['job_id']}"
    )

    sources = [
        (
            "00_full_v9_baseline",
            str(baseline["host"]),
            f"{baseline['remote_directory']}/05_结果/remote_single",
        ),
        (
            "old_ablation",
            str(old_ablation["host"]),
            f"{old_ablation['remote_directory']}/05_结果/remote_ablation",
        ),
        (
            "phi_ablation",
            str(phi_ablation["host"]),
            f"{phi_ablation['remote_directory']}/05_结果/remote_ablation",
        ),
    ]
    counts, updated = sync_once(sources, live_root)

    if not any(counts.values()):
        print("五个任务都还没有生成 TensorBoard 事件文件，请稍后重新运行本脚本。")
        return
    port = choose_port()
    command = [
        str(PYTHON), "-m", "tensorboard.main", "--logdir", str(live_root),
        "--host", "127.0.0.1", "--port", str(port), "--reload_interval", "10",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    process = subprocess.Popen(command, cwd=str(ROOT), creationflags=creationflags)
    time.sleep(2)
    if process.poll() is not None:
        raise RuntimeError("本地 TensorBoard 启动失败")
    url = f"http://127.0.0.1:{port}"
    state = {
        "url": url,
        "live_directory": str(live_root),
        "event_files": counts,
        "initial_updates": updated,
        "sync_interval_seconds": SYNC_INTERVAL_SECONDS,
        "sync_process_pid": os.getpid(),
        "tensorboard_process_pid": process.pid,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoint_downloaded": False,
        "runs": {
            "00_full_v9_baseline": f"Job {baseline['job_id']} 完整V9基线",
            "01_no_spectral_phi_qk": f"Job {old_ablation['job_id']}_0",
            "02_no_spectral_branch": f"Job {old_ablation['job_id']}_1",
            "03_no_spatial_phi_qk": f"Job {phi_ablation['job_id']}_2",
            "04_no_spatial_and_spectral_phi_qk": f"Job {phi_ablation['job_id']}_3",
        },
    }
    LIVE_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    webbrowser.open(url)
    print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)
    print("持续同步已启动；保持本脚本运行即可自动更新。", flush=True)
    try:
        while process.poll() is None:
            time.sleep(SYNC_INTERVAL_SECONDS)
            counts, updated = sync_once(sources, live_root)
            changed = {name: value for name, value in updated.items() if value}
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"远端事件={counts}，本轮更新={changed or '无'}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("正在停止本次持续同步。", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()


if __name__ == "__main__":
    main()

"""生成最小远端上传包，只包含新增空间 Phi 消融所需文件。"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = ROOT / "06_远端运行"
ARCHIVE = REMOTE_ROOT / "v9_phi_factorial_additions_upload.tar.gz"
REPORT = REMOTE_ROOT / "上传内容_空间Phi消融.json"
ROOT_FILES = (
    "00_消融设置.py",
    "01_验收最小消融.py",
    "02_验收真实ICVL_BF16.py",
    "03_训练指定消融.py",
    "README.md",
    "requirements.txt",
)
REMOTE_FILES = (
    "activate_env.sh",
    "login_precheck.sh",
    "train_v9_min_ablation.sbatch",
    "remote_status.py",
)


def selected_files() -> list[Path]:
    files = [ROOT / name for name in ROOT_FILES]
    files.extend((ROOT / "01_代码").rglob("*.py"))
    files.extend((ROOT / "02_配置").rglob("*.json"))
    files.extend((ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1").glob("*"))
    files.extend(REMOTE_ROOT / name for name in REMOTE_FILES)
    return sorted({path.resolve() for path in files if path.is_file()})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    REMOTE_ROOT.mkdir(parents=True, exist_ok=True)
    files = selected_files()
    required = {str((ROOT / name).resolve()) for name in ROOT_FILES}
    required.update(str((REMOTE_ROOT / name).resolve()) for name in REMOTE_FILES)
    missing = sorted(required - {str(path) for path in files})
    if missing:
        raise FileNotFoundError(f"上传包缺少必需文件：{missing}")

    relative = [path.relative_to(ROOT).as_posix() for path in files]
    banned = [name for name in relative if Path(name).suffix.lower() in {".pt", ".pth", ".ckpt"} or "events.out.tfevents" in name]
    banned.extend(name for name in relative if any(part in name.split("/") for part in ("05_结果", "06_历史冻结", "__pycache__")))
    if banned:
        raise RuntimeError(f"上传包混入结果、checkpoint、TensorBoard或历史文件：{banned}")

    with tarfile.open(ARCHIVE, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)

    report = {
        "archive": str(ARCHIVE),
        "archive_sha256": sha256(ARCHIVE),
        "file_count": len(files),
        "archive_mib": ARCHIVE.stat().st_size / 1024**2,
        "files": relative,
        "excluded": ["05_结果", "历史冻结", "checkpoint", "TensorBoard", "ICVL缓存", "__pycache__", "临时文件"],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""准备 V9 远端上传包；只收当前训练必需文件，不包含旧结果和历史目录。"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = ROOT / "07_远端运行"
ARCHIVE = REMOTE_ROOT / "v9_full_attention_upload.tar.gz"
CONTENT_REPORT = REMOTE_ROOT / "上传内容.json"

ROOT_FILES = (
    "00_实验设置.py",
    "01_验收V9结构与合同.py",
    "02_验收真实ICVL_BF16.py",
    "03_训练第十项.py",
    "README.md",
    "V9模型逐层确认.md",
    "V9物理对应与尺度审计.md",
    "requirements.txt",
)


def selected_files() -> list[Path]:
    files = [ROOT / name for name in ROOT_FILES]
    files.extend((ROOT / "01_代码").rglob("*.py"))
    files.extend((ROOT / "02_配置").rglob("*.json"))
    files.extend((ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1").glob("*"))
    files.extend(
        ROOT / "07_远端运行" / name
        for name in (
            "activate_env.sh",
            "login_precheck.sh",
            "train_v9_full_attention.sbatch",
            "remote_status.py",
        )
    )
    return sorted({path.resolve() for path in files if path.is_file()})


def main() -> None:
    REMOTE_ROOT.mkdir(parents=True, exist_ok=True)
    files = selected_files()
    required = {str((ROOT / name).resolve()) for name in ROOT_FILES}
    observed = {str(path) for path in files}
    missing = sorted(required - observed)
    if missing:
        raise FileNotFoundError(f"上传包缺少必需文件：{missing}")

    with tarfile.open(ARCHIVE, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)

    report = {
        "archive": str(ARCHIVE),
        "file_count": len(files),
        "archive_mib": ARCHIVE.stat().st_size / 1024**2,
        "files": [path.relative_to(ROOT).as_posix() for path in files],
        "excluded": ["05_结果", "06_历史冻结", "checkpoint", "TensorBoard", "ICVL缓存", "__pycache__"],
    }
    CONTENT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


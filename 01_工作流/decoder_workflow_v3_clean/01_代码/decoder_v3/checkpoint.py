"""原子写结果，并严格检查 checkpoint 恢复合同。

源码哈希负责追溯；模型结构、协议、标定、损失和设置共同决定能否续训。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_new_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as error:
        raise RuntimeError(f"冻结文件已存在，禁止覆盖：{path}") from error
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def save_checkpoint(path: str | Path, state: dict[str, Any], resume_contract_hash: str) -> None:
    """原子保存断点；源码哈希只追溯，恢复判断使用稳定合同。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            **state,
            "checkpoint_schema_version": 2,
            "resume_contract_hash": resume_contract_hash,
            # 保留旧字段名，旧结果读取工具仍能显示该值。
            "protocol_fingerprint": resume_contract_hash,
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint_checked(
    path: str | Path,
    expected_resume_contract: str,
    map_location: str | torch.device = "cpu",
    accepted_legacy_fingerprints: set[str] | None = None,
) -> dict[str, Any]:
    """严格加载当前合同，或加载已在兼容清单中登记的旧断点。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    observed = payload.get("resume_contract_hash", payload.get("protocol_fingerprint"))
    allowed = {expected_resume_contract, *(accepted_legacy_fingerprints or set())}
    if observed not in allowed:
        raise RuntimeError(f"断点恢复合同不匹配：expected={expected_resume_contract}, observed={observed}")
    return payload

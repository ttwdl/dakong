"""V9 checkpoint 合同：只允许当前模型身份续训。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_SCHEMA_VERSION = 6
PROJECT_VERSION = "v9_clean"


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """原子写入 UTF-8 JSON；中途异常不会留下半个正式结果文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_checkpoint(
    path: str | Path,
    state: dict[str, Any],
    run_version: str,
    model_identity: str,
) -> None:
    """原子保存 V9 断点。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            **state,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "project_version": PROJECT_VERSION,
            "model_identity": model_identity,
            "run_version": run_version,
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint(
    path: str | Path,
    expected_run_version: str,
    expected_model_identity: str,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """加载 V9 断点；旧版本、旧模型和错误合同全部拒绝。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError(
            f"checkpoint schema 不是 V9 的 {CHECKPOINT_SCHEMA_VERSION}：{path}"
        )
    if payload.get("project_version") != PROJECT_VERSION:
        raise RuntimeError("checkpoint 项目身份不是 V9，禁止兼容加载")
    if payload.get("model_identity") != expected_model_identity:
        raise RuntimeError(
            "checkpoint 模型身份不匹配，禁止跨消融或加载旧 V9 checkpoint："
            f"expected={expected_model_identity}, observed={payload.get('model_identity')}"
        )
    observed = payload.get("run_version")
    if observed != expected_run_version:
        raise RuntimeError(
            "checkpoint 实验身份不匹配，禁止续训："
            f"expected={expected_run_version}, observed={observed}"
        )
    return payload


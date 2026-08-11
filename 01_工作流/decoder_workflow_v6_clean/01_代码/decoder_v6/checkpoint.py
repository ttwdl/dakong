"""按项目版本和实验版本保存结果与 checkpoint。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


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


def save_checkpoint(path: str | Path, state: dict[str, Any], run_version: str) -> None:
    """原子保存断点，并记录人可读的运行版本。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            **state,
            "checkpoint_schema_version": 1,
            "run_version": run_version,
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint(
    path: str | Path,
    expected_run_version: str,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """加载 V6 断点；身份不同立即拒绝，禁止跨实验误续训。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("checkpoint_schema_version") != 1:
        raise RuntimeError(
            f"checkpoint schema 不是 V6 的 1：{path}，禁止兼容加载其他实验断点"
        )
    observed = payload.get("run_version")
    if observed != expected_run_version:
        raise RuntimeError(
            "checkpoint 实验身份不匹配，禁止续训："
            f"expected={expected_run_version}, observed={observed}"
        )
    return payload

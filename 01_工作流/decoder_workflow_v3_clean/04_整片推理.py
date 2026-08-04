"""第 04 步（可选）：使用固定标定和 best.pt 重建完整 512x512 measurement。

measurement 必须已经使用当前协议的 Y_ref 归一化。输出为 float32 的
``[121,512,512]`` NPY，并在旁边保存模型、标定、输入和输出哈希。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_torch_python

ensure_torch_python(__file__)

import torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_measurement(path: Path) -> torch.Tensor:
    array = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if array.shape == (512, 512):
        array = array[None, None]
    elif array.shape == (1, 512, 512):
        array = array[None]
    if array.shape != (1, 1, 512, 512):
        raise ValueError(f"measurement 应为 [512,512]、[1,512,512] 或 [1,1,512,512]，实际为 {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("measurement 含 NaN 或 Inf")
    return torch.from_numpy(np.ascontiguousarray(array))


def main() -> None:
    print("[1/6] 读取并检查推理设置")
    from decoder_v3.experiment import load_user_settings

    settings = load_user_settings()
    measurement_path = Path(settings.MEASUREMENT_PATH).expanduser().resolve()
    checkpoint_path = Path(settings.CHECKPOINT_PATH).expanduser().resolve()
    if not measurement_path.is_file():
        raise FileNotFoundError(f"找不到 MEASUREMENT_PATH：{measurement_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 CHECKPOINT_PATH：{checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("512x512 整片推理需要 CUDA GPU；尚未写入输出。")

    print("[2/6] 加载 measurement 和固定标定 release")
    from decoder_v3.experiment import calibration_release, load_protocol

    measurement = load_measurement(measurement_path).cuda()
    release = calibration_release()
    _, protocol, _ = load_protocol()
    response = torch.from_numpy(np.asarray(release.response, dtype=np.float32).copy())[None].cuda()
    uncertainty = torch.from_numpy(np.asarray(release.uncertainty, dtype=np.float32).copy())[None].cuda()

    print("[3/6] 建立整片物理元数据")
    from decoder_v3.protocol import SystemMetadata, make_filter_index_map

    origin = torch.tensor([[0, 0]], device="cuda", dtype=torch.long)
    metadata = SystemMetadata.from_config(
        protocol,
        "frozen_calibration_release",
        uncertainty_map=uncertainty,
        uncertainty_source="calibration_release",
        filter_index_map=make_filter_index_map(1, 512, 512, origin, device="cuda"),
        phase_origin_rc=origin,
        release_hash=release.release_hash,
    )

    print("[4/6] 严格加载 checkpoint")
    from decoder_v3.evaluation import load_compatible_weights
    from decoder_v3.inference import reconstruct_full_image
    from decoder_v3.models import build_model

    model = build_model(settings.SELECTED_MODEL).cuda().eval()
    load_compatible_weights(model, checkpoint_path)
    print("[5/6] 分块重建并融合重叠区域")
    reconstruction = reconstruct_full_image(
        model,
        measurement,
        response,
        metadata,
        block_size=settings.INFERENCE_BLOCK_SIZE,
        stride=settings.INFERENCE_STRIDE,
    )[0].float().cpu().numpy()

    print("[6/6] 保存光谱立方体和推理记录")
    output = Path(settings.INFERENCE_OUTPUT).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, reconstruction, allow_pickle=False)
    record = {
        "model": settings.SELECTED_MODEL,
        "measurement": str(measurement_path),
        "measurement_sha256": file_sha256(measurement_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "calibration_manifest_sha256": release.release_hash,
        "block_size": settings.INFERENCE_BLOCK_SIZE,
        "stride": settings.INFERENCE_STRIDE,
        "output_shape": list(reconstruction.shape),
        "output_sha256": file_sha256(output),
    }
    output.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"整片推理完成：{output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n推理没有开始或已经安全停止：{error}")
        raise SystemExit(1)

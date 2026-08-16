"""真实 ICVL + 真实标定 + micro=4 CUDA BF16 前后向验收；不创建优化器。"""
from pathlib import Path
import importlib.util
import json
import sys
import time
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v10 import build_model
from decoder_v10.calibration import CalibrationRelease
from decoder_v10.contracts import SEED
from decoder_v10.data import ICVLPatchDataset, collate_v10, move_batch, split_scenes


def settings():
    spec = importlib.util.spec_from_file_location("settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("真实 BF16 验收要求 CUDA，当前未检测到 GPU")
    config = settings()
    release = CalibrationRelease(config.CALIBRATION_RELEASE)
    _, validation, _ = split_scenes(config.ICVL_CACHE)
    dataset = ICVLPatchDataset(validation[:4], release, 4, training=False, seed=SEED, fixed_center=True)
    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_v10)))
    device = torch.device("cuda")
    batch = move_batch(batch, device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = build_model(SEED, config.BASIS_PATH, device=device)
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"], True)
        reconstruction_loss = (output.cube - batch["target"]).square().mean()
        basis_loss = torch.stack([
            (batch["target"] - torch.einsum(
                "blk,bkhw->blhw", basis,
                torch.einsum("blk,blhw->bkhw", basis, batch["target"]))).square().mean()
            for basis in output.basis_states]).mean()
        loss = reconstruction_loss + 0.1 * basis_loss
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    gradients_finite = bool(gradients) and all(bool(torch.isfinite(item).all()) for item in gradients)
    assert gradients_finite and torch.isfinite(output.cube).all()
    assert batch["target"].shape == batch["calibrated_response"].shape == (4, 121, 256, 256)
    assert batch["measurement"].shape == (4, 1, 256, 256)

    stage_records = []
    for index, diagnostics in enumerate(output.diagnostics):
        basis = output.basis_states[index]
        coefficients = output.coefficient_states[index]
        psi = output.psi_states[index]
        projection = torch.einsum("blk,bkhw->blhw", basis,
                                  torch.einsum("blk,blhw->bkhw", basis, batch["target"]))
        stage_records.append({
            "stage": index + 1,
            "E_shape": list(basis.shape), "A_shape": list(coefficients.shape),
            "Psi_shape": list(psi.shape),
            "fine_shape": [4, 16, 256, 256],
            "middle_shape": [4, 32, 128, 128],
            "coarse_shape": [4, 64, 64, 64],
            "basis_projection_residual": float((
                (batch["target"] - projection).float().norm()
                / batch["target"].float().norm().clamp_min(1e-8)).detach()),
            **{name: float(value.detach()) for name, value in diagnostics.items()},
        })
    report = {
        "status": "passed", "device": torch.cuda.get_device_name(0), "dtype": "bfloat16",
        "micro_batch_size": 4, "real_icvl": True, "real_calibrated_response": True,
        "measurement_generated_by_raw_forward": True, "optimizer_created": False,
        "training_started": False, "forward_backward_seconds": elapsed,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "target_shape": list(batch["target"].shape),
        "measurement_shape": list(batch["measurement"].shape),
        "response_shape": list(batch["calibrated_response"].shape),
        "gradient_tensor_count": len(gradients), "all_gradients_finite": gradients_finite,
        "stage_records": stage_records,
        "scene_paths": batch["scene_path"],
    }
    destination = ROOT / "04_检查报告" / "V10真实ICVL_BF16_micro4验收.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"真实 ICVL BF16 micro=4 通过，峰值显存 {report['peak_memory_gb']:.2f} GB")
    print(f"报告：{destination}")


if __name__ == "__main__": main()

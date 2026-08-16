"""V10 完整本地训练循环。入口脚本点击运行后调用这里。"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import json
import math
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from . import build_model
from .calibration import CalibrationRelease
from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import EXPERIMENT_VERSION, SEED, as_dict
from .data import ICVLPatchDataset, collate_v10, move_batch, split_scenes
from .evaluation import evaluate_output
from .objectives import LossReferences, v10_loss


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and enabled else nullcontext()


def _rgb(cube: torch.Tensor) -> torch.Tensor:
    image = cube[0, [80, 60, 40]].float().detach().cpu()
    low, high = image.amin(), image.amax()
    return ((image - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)


def _write_figures(writer: SummaryWriter, output, target: torch.Tensor, step: int) -> None:
    writer.add_image("validation/reconstruction_rgb", _rgb(output.cube), step)
    writer.add_image("validation/target_rgb", _rgb(target), step)
    error = (output.cube[0] - target[0]).abs().mean(dim=0, keepdim=True).float().detach().cpu()
    writer.add_image("validation/absolute_error", error / error.amax().clamp_min(1e-8), step)
    try:
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        row, column = target.shape[-2] // 2, target.shape[-1] // 2
        axes[0].plot(target[0, :, row, column].float().cpu(), label="target")
        axes[0].plot(output.cube[0, :, row, column].float().detach().cpu(), label="prediction")
        axes[0].set_title("Center pixel spectrum"); axes[0].legend()
        for index in range(16):
            axes[1].plot(output.basis_states[-1][0, :, index].float().detach().cpu())
        axes[1].set_title("Stage 5 orthogonal basis")
        figure.tight_layout(); writer.add_figure("validation/spectra_and_basis", figure, step); plt.close(figure)
    except ImportError:
        pass


@torch.no_grad()
def validate(model, loader, device, use_bf16: bool, writer, epoch: int):
    model.eval()
    collected = []
    visual_batch = visual_output = None
    for batch in loader:
        batch = move_batch(batch, device)
        with _autocast(device, use_bf16):
            output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"], True)
        collected.append(evaluate_output(output, batch["target"], batch["measurement"],
                                         batch["calibrated_response"], batch["metadata"]))
        if visual_batch is None:
            visual_batch, visual_output = batch, output
    means = {name: sum(item[name] for item in collected) / len(collected) for name in collected[0]}
    for name, value in means.items():
        writer.add_scalar(f"validation/{name}", value, epoch)
    if visual_batch is not None:
        _write_figures(writer, visual_output, visual_batch["target"], epoch)
    return means


def run_training(settings) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("V10 本地正式训练要求 CUDA；当前没有检测到可用 GPU")
    device = torch.device("cuda")
    release = CalibrationRelease(settings.CALIBRATION_RELEASE)
    train_scenes, validation_scenes, _ = split_scenes(settings.ICVL_CACHE)
    train_data = ICVLPatchDataset(train_scenes, release, settings.PATCHES_PER_EPOCH, True, SEED)
    validation_data = ICVLPatchDataset(validation_scenes, release, 20, False, SEED, fixed_center=True)
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=settings.MICRO_BATCH_SIZE, shuffle=True,
                              num_workers=0, collate_fn=collate_v10, generator=loader_generator)
    validation_loader = DataLoader(validation_data, batch_size=settings.MICRO_BATCH_SIZE, shuffle=False,
                                   num_workers=0, collate_fn=collate_v10)

    model = build_model(SEED, settings.BASIS_PATH, device=device)
    references = LossReferences.load(settings.LOSS_REFERENCE_PATH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.LEARNING_RATE,
                                  weight_decay=settings.WEIGHT_DECAY)
    def learning_rate_factor(epoch: int) -> float:
        if epoch < settings.WARMUP_EPOCHS:
            return max((epoch + 1) / settings.WARMUP_EPOCHS, 1e-8)
        progress = (epoch - settings.WARMUP_EPOCHS) / max(settings.EPOCHS - settings.WARMUP_EPOCHS, 1)
        minimum = settings.MINIMUM_LEARNING_RATE / settings.LEARNING_RATE
        return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)

    run_directory = settings.RESULT_ROOT / EXPERIMENT_VERSION
    tensorboard_directory = run_directory / "tensorboard"
    run_directory.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(tensorboard_directory)
    writer.add_text("metadata/contract", json.dumps(as_dict(), ensure_ascii=False, indent=2), 0)
    writer.add_text("metadata/basis_anchor_sha256", model.basis_anchor_sha256, 0)
    writer.add_text("metadata/loss_reference_sha256", references.sha256, 0)
    start_epoch, global_step, best_rmse = 0, 0, float("inf")
    last_path = run_directory / "last.pt"
    if last_path.is_file():
        state = load_checkpoint(last_path, model, optimizer, scheduler, references.sha256, loader_generator)
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_rmse = float(state["best_rmse"])

    for epoch in range(start_epoch, settings.EPOCHS):
        epoch_start = time.perf_counter()
        train_data.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        clipped_steps = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, settings.USE_BF16):
                output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"], True)
                loss, parts = v10_loss(output, batch["target"], batch["measurement"],
                                       batch["calibrated_response"], batch["metadata"], references)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.GRADIENT_CLIP)
            clipped = float(gradient_norm) > settings.GRADIENT_CLIP
            clipped_steps += int(clipped)
            optimizer.step()
            writer.add_scalar("train/total_loss", float(loss.detach()), global_step)
            for name, value in parts.items(): writer.add_scalar(f"loss/{name}", float(value), global_step)
            writer.add_scalar("optimization/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("optimization/gradient_norm", float(gradient_norm), global_step)
            writer.add_scalar("basis/projection_residual", float(parts["raw_basis"]), global_step)
            writer.add_scalar("residual/orthogonal_reconstruction_loss",
                              float(parts["raw_residual"]), global_step)
            writer.add_scalar("basis/measurement_residual", float(parts["raw_measurement"]), global_step)
            overlaps = torch.linalg.svdvals(
                model.basis_anchor.T.float() @ output.basis_states[-1][0].float())
            principal_angle = torch.acos(overlaps.clamp(-1, 1).amin())
            writer.add_scalar("basis/anchor_principal_angle", float(principal_angle.detach()), global_step)
            for stage_index, diagnostics in enumerate(output.diagnostics, 1):
                for name, value in diagnostics.items():
                    writer.add_scalar(f"stage_{stage_index}/{name}", float(value.detach()), global_step)
                writer.add_scalar(f"basis/delta_e_rms_stage_{stage_index}",
                                  float(diagnostics["basis_delta_frobenius"].detach()) / (121 * 16) ** 0.5,
                                  global_step)
                writer.add_scalar(f"coefficient/delta_a_rms_stage_{stage_index}",
                                  float(diagnostics["coefficient_update_rms"].detach()), global_step)
                if stage_index > 1:
                    writer.add_scalar(f"memory/effect_stage_{stage_index}",
                                      float(diagnostics["memory_effect"].detach()), global_step)
            writer.add_scalar("basis/orthogonality_error",
                              max(float(item["basis_orthogonality_error"].detach()) for item in output.diagnostics),
                              global_step)
            for scale in ("fine", "middle", "coarse"):
                writer.add_scalar(f"response/psi_rms_{scale}",
                                  sum(float(item[f"psi_rms_{scale}"].detach()) for item in output.diagnostics) / 5,
                                  global_step)
            global_step += 1
        scheduler.step()
        seconds = time.perf_counter() - epoch_start
        writer.add_scalar("optimization/gradient_clip_ratio", clipped_steps / max(len(train_loader), 1), epoch)
        writer.add_scalar("runtime/epoch_seconds", seconds, epoch)
        writer.add_scalar("runtime/peak_memory_gb", torch.cuda.max_memory_allocated() / 1024**3, epoch)
        writer.add_scalar("runtime/patches_per_second", len(train_data) / seconds, epoch)
        writer.add_scalar("runtime/eta_hours", seconds * (settings.EPOCHS - epoch - 1) / 3600, epoch)

        metrics = None
        if (epoch + 1) % settings.VALIDATION_INTERVAL == 0 or epoch + 1 == settings.EPOCHS:
            metrics = validate(model, validation_loader, device, settings.USE_BF16, writer, epoch + 1)
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                save_checkpoint(run_directory / "best.pt", model, optimizer, scheduler, epoch,
                                global_step, best_rmse, references.sha256, loader_generator)
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, global_step,
                        best_rmse, references.sha256, loader_generator)
        if (epoch + 1) % settings.CHECKPOINT_INTERVAL == 0:
            save_checkpoint(run_directory / f"epoch_{epoch + 1:03d}.pt", model, optimizer, scheduler,
                            epoch, global_step, best_rmse, references.sha256, loader_generator)
        writer.flush()

    completed = {"fixed_epochs_completed": settings.EPOCHS, "best_validation_rmse": best_rmse,
                 "research_convergence_claim": False, "note": "训练轮数结束不等于科研结论成立"}
    (run_directory / "training_completed.json").write_text(
        json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
    writer.close()
    return run_directory

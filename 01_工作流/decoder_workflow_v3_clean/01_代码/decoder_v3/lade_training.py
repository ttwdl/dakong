"""LADE-DUN 独有的第一阶段潜空间预训练。

普通模型不经过本文件。LADE-DUN 先让真值编码器学习可重建的潜表示，并训练
扩散网络预测潜噪声；完成后再回到 ``training.py`` 的统一九阶段重建训练。
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .checkpoint import load_checkpoint_checked, save_checkpoint
from .data import capture_rng_state, move_batch, restore_rng_state
from .models import FullLADEDUN
from .objectives import LossReferences, charbonnier
from .protocol import physical_initial
from .training import close_writer, create_writer


def pretrain_lade_latent(
    model: FullLADEDUN,
    train_loader,
    resume_contract_hash: str,
    run_directory: str | Path,
    references: LossReferences,
    epochs: int = 20,
    tensorboard_title: str = "K16 V3 logical run",
    accepted_legacy_fingerprints: set[str] | None = None,
) -> dict:
    """真值潜自编码加随机时间步噪声预测，并支持逐 batch 精确恢复。"""
    device = next(model.parameters()).device
    run_directory = Path(run_directory)
    final_path = run_directory / "lade_latent_pretrain.pt"
    resume_path = run_directory / "lade_latent_last.pt"
    loader_generator = getattr(train_loader, "generator", None)
    writer = None

    # 第一阶段只更新 latent_prior，其他重建参数暂时冻结。
    model.set_training_phase("latent_pretrain")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.latent_prior.parameters():
        parameter.requires_grad_(True)

    if final_path.is_file():
        saved = load_checkpoint_checked(final_path, resume_contract_hash, device, accepted_legacy_fingerprints)
        if saved.get("latent_reference") != references.latent_reference or saved.get("pretrain_epochs") != epochs:
            raise RuntimeError("LADE 第一阶段断点的潜空间参考值或训练轮数不匹配")
        model.load_state_dict(saved["model"])
        result = saved["result"]
    else:
        optimizer = torch.optim.AdamW(model.latent_prior.parameters(), lr=1e-4, weight_decay=1e-4)
        start_epoch = 0
        start_cursor = 0
        history: list[float] = []
        carried_loss_sum = 0.0
        carried_batch_count = 0
        elapsed_before_resume = 0.0
        optimizer_step = 0
        if resume_path.is_file():
            saved = load_checkpoint_checked(resume_path, resume_contract_hash, device, accepted_legacy_fingerprints)
            if saved.get("latent_reference") != references.latent_reference or saved.get("pretrain_epochs") != epochs:
                raise RuntimeError("LADE 第一阶段恢复断点的潜空间参考值或训练轮数不匹配")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start_epoch = int(saved["epoch"])
            start_cursor = int(saved["batch_cursor"])
            history = list(saved["history"])
            carried_loss_sum = float(saved["epoch_loss_sum"])
            carried_batch_count = int(saved["epoch_batch_count"])
            elapsed_before_resume = float(saved.get("elapsed_seconds", 0.0))
            optimizer_step = int(saved.get("optimizer_step", 0))
            restore_rng_state(saved["rng_state"], loader_generator)

        segment_start = time.perf_counter()
        total_steps = optimizer_step
        writer = create_writer(
            run_directory,
            purge_step=optimizer_step + 1 if optimizer_step else None,
            panel_title=tensorboard_title,
        )
        try:
            for epoch in range(start_epoch, epochs):
                if hasattr(train_loader.dataset, "set_epoch"):
                    train_loader.dataset.set_epoch(epoch)
                total = carried_loss_sum if epoch == start_epoch else 0.0
                count = carried_batch_count if epoch == start_epoch else 0
                cursor = start_cursor if epoch == start_epoch else 0
                for batch_index, raw_batch in enumerate(train_loader):
                    if batch_index < cursor:
                        continue
                    batch = move_batch(raw_batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    condition_cube = physical_initial(batch["measurement"], batch["calibrated_response"], batch["metadata"])
                    truth_latent = model.latent_prior.encode_truth(batch["target"], condition_cube)
                    reconstruction = model.latent_prior.decode_truth(truth_latent)
                    condition = model.latent_prior.condition_encoder(condition_cube)
                    predicted_noise, target_noise, _ = model.latent_prior.diffusion_training_pair(truth_latent, condition)
                    reconstruction_loss = charbonnier(reconstruction - batch["target"])
                    diffusion_loss = charbonnier(predicted_noise - target_noise) / references.latent_reference
                    loss = reconstruction_loss + diffusion_loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("LADE 潜预训练出现 NaN 或 Inf")
                    loss.backward()
                    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.latent_prior.parameters(), 1.0))
                    optimizer.step()
                    total += float(loss.detach())
                    count += 1
                    total_steps += 1
                    optimizer_step += 1
                    if optimizer_step % 5 == 0:
                        writer.add_scalar("phase1/total_loss", float(loss.detach()), optimizer_step)
                        writer.add_scalar("phase1/reconstruction_loss", float(reconstruction_loss.detach()), optimizer_step)
                        writer.add_scalar("phase1/diffusion_loss", float(diffusion_loss.detach()), optimizer_step)
                        writer.add_scalar("phase1/learning_rate", optimizer.param_groups[0]["lr"], optimizer_step)
                        writer.add_scalar("phase1/gradient_norm", gradient_norm, optimizer_step)
                    save_checkpoint(
                        resume_path,
                        {
                            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                            "batch_cursor": batch_index + 1, "history": history, "epoch_loss_sum": total,
                            "epoch_batch_count": count,
                            "elapsed_seconds": elapsed_before_resume + time.perf_counter() - segment_start,
                            "rng_state": capture_rng_state(loader_generator), "phase": "latent_pretrain",
                            "latent_reference": references.latent_reference, "pretrain_epochs": epochs,
                            "optimizer_step": optimizer_step,
                        },
                        resume_contract_hash,
                    )
                history.append(total / max(count, 1))
                writer.add_scalar("phase1/epoch_loss", history[-1], optimizer_step)
                writer.flush()
                save_checkpoint(
                    resume_path,
                    {
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                        "batch_cursor": 0, "history": history, "epoch_loss_sum": 0.0, "epoch_batch_count": 0,
                        "elapsed_seconds": elapsed_before_resume + time.perf_counter() - segment_start,
                        "rng_state": capture_rng_state(loader_generator), "phase": "latent_pretrain",
                        "latent_reference": references.latent_reference, "pretrain_epochs": epochs,
                        "optimizer_step": optimizer_step,
                    },
                    resume_contract_hash,
                )
                carried_loss_sum = 0.0
                carried_batch_count = 0
                start_cursor = 0
        finally:
            close_writer(writer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds = elapsed_before_resume + time.perf_counter() - segment_start
        result = {
            "phase": "latent_pretrain", "epochs": epochs, "steps": total_steps,
            "optimizer_step": optimizer_step,
            "gpu_seconds": elapsed_seconds if device.type == "cuda" else None,
            "wall_seconds": elapsed_seconds, "history": history,
            "training_diffusion_steps": model.latent_prior.training_diffusion_steps,
            "noise_prediction_target": True, "step_exact_resume": True,
        }
        save_checkpoint(
            final_path,
            {
                "model": model.state_dict(), "result": result, "phase": "latent_pretrain",
                "latent_reference": references.latent_reference, "pretrain_epochs": epochs,
            },
            resume_contract_hash,
        )

    # 第二阶段恢复重建参数，只继续冻结真值编码器和解码器。
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in model.latent_prior.truth_encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.latent_prior.truth_decoder.parameters():
        parameter.requires_grad_(False)
    model.set_training_phase("reconstruction")
    return result

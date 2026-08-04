"""把一项实验从模型建立、训练、checkpoint 一直运行到正式评估。

负责统一损失、反向传播、梯度裁剪、固定验证、TensorBoard 和逐 batch 断点。
LADE-DUN 独有第一阶段在 ``lade_training.py``。建议先看 ``run_training`` 掌握
七个大步骤，再看 ``train_model`` 的逐 epoch 细节。训练张量合同为：measurement
``[B,1,H,W]``，calibrated_response 和 target ``[B,121,H,W]``。

不要改变损失调用、随机状态恢复、优化器 step 或 checkpoint 保存的先后顺序。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn

from .checkpoint import atomic_write_new_json, canonical_hash, load_checkpoint_checked, save_checkpoint
from .data import capture_rng_state, move_batch, restore_rng_state, set_experiment_random_state
from .evaluation import evaluate_bank
from .experiment import (
    PROJECT_ROOT,
    calibration_release,
    configuration_hash,
    load_protocol,
    make_formal_loaders,
    make_loaders,
    result_root,
    settings_source_hash,
)
from .models import FullCPGRDLUF, FullHerosNet, FullLADEDUN, build_model, count_parameters
from .objectives import LOSS_NAMES, LOSS_PROFILES, LossReferences, charbonnier, normalized_core_loss, raw_components
from .protocol import ReconstructionOutput, SystemMetadata, physical_initial, sha256_file


# =============================================================================
# 1. TensorBoard：只记录训练过程，正式结果仍以 final_summary.json 为准
# =============================================================================


TENSORBOARD_LOG_SCHEMA_VERSION = 1
TENSORBOARD_RELATIVE_PATH = "tensorboard"


def tensorboard_metadata(model: str, seed: int, group: str, profile: str, ablation: str | None) -> dict:
    title = f"{model} | {seed} | {group} | {profile} | {ablation or 'none'}"
    return {
        "schema_version": TENSORBOARD_LOG_SCHEMA_VERSION,
        "relative_path": TENSORBOARD_RELATIVE_PATH,
        "run_identity": {
            "model": model,
            "seed": int(seed),
            "group": group,
            "loss_profile": profile,
            "ablation": ablation,
        },
        "panel_title": title,
    }


def create_writer(
    run_directory: str | Path,
    *,
    purge_step: int | None = None,
    panel_title: str = "K16 V3 logical run",
) -> Any:
    """建立 TensorBoard writer；导入模块本身不要求本地安装 TensorBoard。"""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as error:
        raise RuntimeError("训练环境缺少 tensorboard；请按 requirements.txt 配置远端 decoder 环境") from error
    log_directory = Path(run_directory) / TENSORBOARD_RELATIVE_PATH
    log_directory.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_directory), purge_step=purge_step)
    writer.add_text("run/panel_title", panel_title, 0)
    writer.add_custom_scalars({
        panel_title: {
            "训练总损失": ["Multiline", ["train/total_loss", "phase2/total_loss"]],
            "七项归一化损失": ["Multiline", [
                "loss/amplitude", "loss/shape", "loss/measurement",
                "loss/spectral_gradient", "loss/spatial_gradient", "loss/dark", "loss/phase",
            ]],
            "checkpoint-40 重建质量": ["Multiline", [
                "validation/checkpoint_40_J", "validation/rmse", "validation/sam",
                "validation/rmse_dark", "validation/period_abs",
            ]],
            "优化状态": ["Multiline", ["optimization/learning_rate", "optimization/gradient_norm"]],
            "运行资源": ["Multiline", ["runtime/epoch_seconds", "runtime/patches_per_second", "runtime/peak_memory_gb"]],
            "网络专用附加损失": ["Multiline", [
                "extra/heros_stage_5_amplitude", "extra/heros_stage_6_amplitude",
                "extra/lade_latent_alignment", "extra/cpg_bounded_correction",
                "phase1/reconstruction_loss", "phase1/diffusion_loss",
            ]],
        }
    })
    return writer


def close_writer(writer: Any | None) -> None:
    if writer is not None:
        writer.flush()
        writer.close()


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-4
    minimum_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    patches_per_epoch: int = 1024
    effective_batch_size: int = 4
    minimum_epochs: int = 100
    maximum_epochs: int = 100
    validation_interval: int = 5
    plateau_validations: int = 10
    improvement_threshold: float = 0.002
    gradient_clip: float = 1.0
    use_bf16_amp: bool = True


def _rms_normalize(latent: Tensor) -> Tensor:
    dimensions = tuple(range(1, latent.ndim))
    scale = latent.detach().float().square().mean(dim=dimensions, keepdim=True).sqrt().clamp_min(1e-6)
    return latent / scale.to(latent.dtype)


def total_loss(
    model: nn.Module,
    output: ReconstructionOutput,
    batch: dict,
    references: LossReferences,
    profile: str,
) -> tuple[Tensor, dict[str, Tensor]]:
    total, details = normalized_core_loss(
        output.cube,
        batch["target"],
        batch["measurement"],
        batch["calibrated_response"],
        batch["metadata"],
        references,
        profile,
    )
    if isinstance(model, FullHerosNet):
        for index in (5, 6):
            extra = charbonnier(output.stage_outputs[index] - batch["target"]) / references.values["amplitude"]
            total = total + 0.5 * extra
            details[f"heros_stage_{index}_amplitude"] = extra
    if isinstance(model, FullLADEDUN) and model.training_phase == "reconstruction":
        condition_cube = physical_initial(batch["measurement"], batch["calibrated_response"], batch["metadata"])
        latent_truth = model.latent_prior.encode_truth(batch["target"], condition_cube).detach()
        latent_alignment = charbonnier(
            _rms_normalize(output.diagnostics["latent"]) - _rms_normalize(latent_truth)
        ) / references.latent_reference
        total = total + latent_alignment
        details["lade_latent_alignment_gamma_1"] = latent_alignment
    if isinstance(model, FullCPGRDLUF):
        correction = output.diagnostics["correction_regularizer"]
        total = total + 0.01 * correction
        details["cpg_all_stage_bounded_correction_regularizer"] = correction
    details["total"] = total
    return total, details


def component_gradient_shares(model: nn.Module, batch: dict, references: LossReferences, profile: str) -> dict[str, float]:
    output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
    components = raw_components(
        output.cube,
        batch["target"],
        batch["measurement"],
        batch["calibrated_response"],
        batch["metadata"],
    )
    norms = {}
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for name, weight in zip(LOSS_NAMES, LOSS_PROFILES[profile]):
        weighted = components[name] * weight / (references.values[name] + 1e-8)
        gradients = torch.autograd.grad(weighted, parameters, retain_graph=True, allow_unused=True)
        norms[name] = math.sqrt(sum(float(gradient.detach().float().square().sum()) for gradient in gradients if gradient is not None))
    total = sum(norms.values())
    return {name: value / max(total, 1e-20) for name, value in norms.items()}


def _next_stale_validations(epoch_number: int, minimum_epochs: int, improved: bool, current: int) -> int:
    if epoch_number < minimum_epochs:
        return 0
    return 0 if improved else current + 1


def _checkpoint_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    *,
    epoch: int,
    batch_cursor: int,
    history: list[dict],
    strict_best_j: float,
    control_best_j: float,
    stale_validations: int,
    epoch_loss_sum: float,
    epoch_batch_count: int,
    epoch_detail_sums: dict[str, float],
    optimizer_step: int,
    config: TrainingConfig,
    profile: str,
    references: LossReferences,
    loader_generator: torch.Generator | None,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "history": history,
        "strict_best_j": strict_best_j,
        "control_best_j": control_best_j,
        "stale_validations": stale_validations,
        "epoch_loss_sum": epoch_loss_sum,
        "epoch_batch_count": epoch_batch_count,
        "epoch_detail_sums": epoch_detail_sums,
        "optimizer_step": optimizer_step,
        "training_config": asdict(config),
        "loss_profile": profile,
        "loss_bank_hash": references.bank_hash,
        "rng_state": capture_rng_state(loader_generator),
    }


def train_model(
    model: nn.Module,
    train_loader,
    validate: Callable[[nn.Module, bool], float | dict[str, float]],
    references: LossReferences,
    profile: str,
    resume_contract_hash: str,
    run_directory: str | Path,
    config: TrainingConfig = TrainingConfig(),
    resume: bool = True,
    tensorboard_title: str = "K16 V3 logical run",
    tensorboard_step_offset: int = 0,
    accepted_legacy_fingerprints: set[str] | None = None,
) -> dict:
    if len(train_loader.dataset) != config.patches_per_epoch:
        raise RuntimeError(
            f"训练数据块数与任务合同不一致："
            f"dataset={len(train_loader.dataset)}, expected={config.patches_per_epoch}"
        )
    micro_batch = int(train_loader.batch_size or 1)
    if config.effective_batch_size % micro_batch:
        raise RuntimeError("微批大小必须整除有效 batch=4")
    accumulation_steps = config.effective_batch_size // micro_batch
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=config.minimum_learning_rate,
    )
    run_directory = Path(run_directory)
    checkpoint_path = run_directory / "last.pt"
    loader_generator = getattr(train_loader, "generator", None)
    start_epoch = 0
    start_cursor = 0
    history: list[dict] = []
    strict_best_j = float("inf")
    control_best_j = float("inf")
    stale_validations = 0
    carried_loss_sum = 0.0
    carried_batch_count = 0
    carried_detail_sums: dict[str, float] = {}
    optimizer_step = 0
    writer = None
    if resume and checkpoint_path.is_file():
        saved = load_checkpoint_checked(checkpoint_path, resume_contract_hash, device, accepted_legacy_fingerprints)
        if saved.get("loss_bank_hash") != references.bank_hash or saved.get("training_config") != asdict(config):
            raise RuntimeError("断点的 loss bank 或训练配置与当前运行不一致")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        start_cursor = int(saved["batch_cursor"])
        history = saved["history"]
        strict_best_j = float(saved["strict_best_j"])
        control_best_j = float(saved["control_best_j"])
        stale_validations = int(saved["stale_validations"])
        carried_loss_sum = float(saved["epoch_loss_sum"])
        carried_batch_count = int(saved["epoch_batch_count"])
        carried_detail_sums = {name: float(value) for name, value in saved.get("epoch_detail_sums", {}).items()}
        optimizer_step = int(saved.get("optimizer_step", 0))
        restore_rng_state(saved["rng_state"], loader_generator)
    purge_step = tensorboard_step_offset + optimizer_step + 1 if optimizer_step else None
    writer = create_writer(run_directory, purge_step=purge_step, panel_title=tensorboard_title)
    try:
      for epoch in range(start_epoch, config.maximum_epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        if epoch < config.warmup_epochs:
            warmup_lr = config.learning_rate * (epoch + 1) / config.warmup_epochs
            for group in optimizer.param_groups:
                group["lr"] = warmup_lr
        model.train()
        epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_loss_sum = carried_loss_sum if epoch == start_epoch else 0.0
        epoch_batch_count = carried_batch_count if epoch == start_epoch else 0
        epoch_detail_sums = dict(carried_detail_sums) if epoch == start_epoch else {}
        cursor = start_cursor if epoch == start_epoch else 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, raw_batch in enumerate(train_loader):
            if batch_index < cursor:
                continue
            batch = move_batch(raw_batch, device)
            amp_enabled = config.use_bf16_amp and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
                loss, details = total_loss(model, output, batch, references, profile)
                scaled_loss = loss / accumulation_steps
            if not torch.isfinite(loss):
                raise RuntimeError("训练出现 NaN 或 Inf")
            scaled_loss.backward()
            epoch_loss_sum += float(loss.detach())
            epoch_batch_count += 1
            for name, value in details.items():
                epoch_detail_sums[name] = epoch_detail_sums.get(name, 0.0) + float(value.detach())
            should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(train_loader)
            if not should_step:
                continue
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            event_step = tensorboard_step_offset + optimizer_step
            if optimizer_step % 5 == 0:
                prefix = "phase2" if isinstance(model, FullLADEDUN) else "train"
                writer.add_scalar(f"{prefix}/total_loss", float(loss.detach()), event_step)
                writer.add_scalar("optimization/learning_rate", optimizer.param_groups[0]["lr"], event_step)
                writer.add_scalar("optimization/gradient_norm", gradient_norm, event_step)
        row = {"epoch": epoch, "loss": epoch_loss_sum / max(epoch_batch_count, 1), "lr": optimizer.param_groups[0]["lr"]}
        epoch_step = tensorboard_step_offset + optimizer_step
        for name in LOSS_NAMES:
            writer.add_scalar(f"loss/{name}", epoch_detail_sums[f"normalized_{name}"] / max(epoch_batch_count, 1), epoch_step)
        extra_tags = {
            "heros_stage_5_amplitude": "extra/heros_stage_5_amplitude",
            "heros_stage_6_amplitude": "extra/heros_stage_6_amplitude",
            "lade_latent_alignment_gamma_1": "extra/lade_latent_alignment",
            "cpg_all_stage_bounded_correction_regularizer": "extra/cpg_bounded_correction",
        }
        for detail_name, tag in extra_tags.items():
            if detail_name in epoch_detail_sums:
                writer.add_scalar(tag, epoch_detail_sums[detail_name] / max(epoch_batch_count, 1), epoch_step)
        meaningful_improvement = False
        if (epoch + 1) % config.validation_interval == 0:
            validation_result = validate(model, True)
            validation_metrics = {"J": float(validation_result)} if not isinstance(validation_result, dict) else validation_result
            j_value = float(validation_metrics["J"])
            row["checkpoint_40_J"] = j_value
            validation_tags = {
                "J": "validation/checkpoint_40_J",
                "rmse": "validation/rmse",
                "sam": "validation/sam",
                "rmse_dark": "validation/rmse_dark",
                "period_abs": "validation/period_abs",
                "sam_coverage": "validation/sam_coverage",
            }
            for name, tag in validation_tags.items():
                if name in validation_metrics:
                    writer.add_scalar(tag, float(validation_metrics[name]), epoch_step)
            if j_value < strict_best_j:
                strict_best_j = j_value
                save_checkpoint(
                    run_directory / "best.pt",
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "strict_best_j": strict_best_j,
                        "loss_profile": profile,
                        "loss_bank_hash": references.bank_hash,
                        "optimizer_step": optimizer_step,
                    },
                    resume_contract_hash,
                )
            if j_value < control_best_j * (1.0 - config.improvement_threshold):
                control_best_j = j_value
                meaningful_improvement = True
            stale_validations = _next_stale_validations(epoch + 1, config.minimum_epochs, meaningful_improvement, stale_validations)
            if epoch + 1 > config.warmup_epochs:
                scheduler.step(j_value)
        history.append(row)
        epoch_seconds = time.perf_counter() - epoch_started
        writer.add_scalar("runtime/epoch_seconds", epoch_seconds, epoch_step)
        writer.add_scalar("runtime/patches_per_second", config.patches_per_epoch / max(epoch_seconds, 1e-9), epoch_step)
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else 0.0
        writer.add_scalar("runtime/peak_memory_gb", peak_memory_gb, epoch_step)
        writer.flush()
        save_checkpoint(
            checkpoint_path,
            _checkpoint_state(
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                batch_cursor=0,
                history=history,
                strict_best_j=strict_best_j,
                control_best_j=control_best_j,
                stale_validations=stale_validations,
                epoch_loss_sum=0.0,
                epoch_batch_count=0,
                epoch_detail_sums={},
                optimizer_step=optimizer_step,
                config=config,
                profile=profile,
                references=references,
                loader_generator=loader_generator,
            ),
            resume_contract_hash,
        )
      return {"status": "completed_fixed_100_epochs", "epochs": config.maximum_epochs, "best_j": strict_best_j, "last_j": history[-1].get("checkpoint_40_J"), "optimizer_step": optimizer_step}
    finally:
        close_writer(writer)


# =============================================================================
# 6. 单项正式实验入口：把加载、训练、best.pt 和正式评估串起来
# =============================================================================


def code_sha256() -> str:
    """计算当前 Python 源码总哈希，仅用于科研追溯。"""
    rows = []
    code_root = PROJECT_ROOT / "01_代码"
    for path in sorted(code_root.rglob("*.py")):
        rows.append((path.relative_to(code_root).as_posix(), sha256_file(path)))
    return canonical_hash({"files": rows})


def state_schema_sha256(model: torch.nn.Module) -> str:
    """只记录参数名称和形状，不读取或复制模型权重。"""
    rows = [(name, list(value.shape)) for name, value in model.state_dict().items()]
    encoded = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resume_contract_hash(
    model: torch.nn.Module,
    experiment: dict,
    protocol_hash: str,
    loss_bank_hash: str,
    training_config: TrainingConfig,
) -> str:
    """生成稳定恢复合同；中文注释和文件移动不会让有效断点失效。"""
    return canonical_hash(
        {
            "experiment": experiment,
            "protocol_hash": protocol_hash,
            "loss_bank_hash": loss_bank_hash,
            "state_schema_sha256": state_schema_sha256(model),
            "training_config": asdict(training_config),
            "lade_pretrain_epochs": 20 if isinstance(model, FullLADEDUN) else None,
        }
    )


def legacy_fingerprints(experiment: dict) -> set[str]:
    """只接受重构前明确登记的同模型、同种子旧指纹。"""
    path = PROJECT_ROOT / "02_配置" / "旧断点兼容清单_20260804.json"
    if not path.is_file():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    key = f"{experiment['model']}|{experiment['seed']}"
    value = payload.get("legacy_experiment_fingerprints", {}).get(key)
    return {value} if value else set()


def run_directory(experiment: dict) -> Path:
    """返回某一模型和种子的正式结果目录。"""
    name = f"{experiment['model']}_seed{experiment['seed']}_{experiment['loss_profile']}"
    return result_root() / "formal_main" / name


def run_training(experiment: dict) -> Path:
    """按照七个明确步骤训练 ``00_实验设置.py`` 选定的一项实验。"""
    # 第 1 步：检查 GPU。失败时尚未创建任何正式结果。
    if not torch.cuda.is_available():
        raise RuntimeError("正式训练必须在 CUDA GPU 上运行。本地请先运行 01_检查V3Clean.py。")

    # 第 2 步：加载固定标定，并把 release 哈希写入有效实验设置。
    release = calibration_release(experiment["calibration_release"])
    experiment = {**experiment, "calibration_release_hash": release.release_hash}
    output_directory = run_directory(experiment)
    final_path = output_directory / "final_summary.json"
    if final_path.is_file():
        print(f"该实验已经完成：{final_path}")
        return final_path

    # 第 3 步：建立冻结协议、模型、恢复合同和 DataLoader。
    manifest, _, references = load_protocol()
    set_experiment_random_state(experiment["seed"])
    model = build_model(experiment["model"]).to("cuda")
    training_config = TrainingConfig(
        minimum_epochs=experiment["epochs"],
        maximum_epochs=experiment["epochs"],
        patches_per_epoch=experiment["patches_per_epoch"],
    )
    contract_hash = resume_contract_hash(
        model,
        experiment,
        manifest["protocol_hash"],
        references.bank_hash,
        training_config,
    )
    accepted_legacy = legacy_fingerprints(experiment)
    loaders = make_loaders(experiment)

    # 第 4 步：冻结真正生效的设置；同一结果目录不允许混入另一项实验。
    configuration_record = {
        "effective_configuration": experiment,
        "configuration_hash": configuration_hash(experiment),
        "settings_source_sha256": settings_source_hash(),
        "resume_contract_hash": contract_hash,
    }
    configuration_path = output_directory / "effective_configuration.json"
    if configuration_path.is_file():
        observed = json.loads(configuration_path.read_text(encoding="utf-8"))
        contract_fields = ("effective_configuration", "configuration_hash", "resume_contract_hash")
        if any(observed.get(name) != configuration_record[name] for name in contract_fields):
            raise RuntimeError(f"结果目录中的有效配置与当前设置不同：{configuration_path}")
    else:
        atomic_write_new_json(configuration_path, configuration_record)

    def validate(current_model: torch.nn.Module, _subset: object) -> dict:
        """每五轮只使用冻结的 checkpoint-40 验证集。"""
        _, report = evaluate_bank(
            current_model,
            loaders["checkpoint_accurate"],
            loaders["checkpoint_calibrated"],
            True,
            "checkpoint_40",
        )
        return {
            "J": report["J"],
            "rmse": report["values"]["rmse"],
            "sam": report["values"]["sam"],
            "rmse_dark": report["values"]["rmse_dark"],
            "period_abs": report["values"]["period_abs"],
            "sam_coverage": report["sam_coverage"],
        }

    tensorboard = tensorboard_metadata(
        experiment["model"],
        experiment["seed"],
        "formal_main",
        experiment["loss_profile"],
        None,
    )

    # 第 5 步：LADE-DUN 先做潜空间预训练，其他模型直接进入统一训练。
    lade_pretrain = None
    if isinstance(model, FullLADEDUN):
        from .lade_training import pretrain_lade_latent

        lade_pretrain = pretrain_lade_latent(
            model,
            loaders["train"],
            contract_hash,
            output_directory,
            references,
            epochs=20,
            tensorboard_title=tensorboard["panel_title"],
            accepted_legacy_fingerprints=accepted_legacy,
        )

    # 第 6 步：执行统一训练，并严格恢复已有 last.pt。
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    training_result = train_model(
        model,
        loaders["train"],
        validate,
        references,
        experiment["loss_profile"],
        contract_hash,
        output_directory,
        training_config,
        tensorboard_title=tensorboard["panel_title"],
        tensorboard_step_offset=0 if lade_pretrain is None else int(lade_pretrain["optimizer_step"]),
        accepted_legacy_fingerprints=accepted_legacy,
    )
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start_time

    # 第 7 步：严格加载 best.pt，在正式 bank 上评估并写 final_summary.json。
    best_checkpoint = output_directory / "best.pt"
    saved = load_checkpoint_checked(best_checkpoint, contract_hash, torch.device("cuda"), accepted_legacy)
    model.load_state_dict(saved["model"])
    formal_accurate, formal_calibrated = make_formal_loaders()
    _, formal_result = evaluate_bank(model, formal_accurate, formal_calibrated, False, "formal_selection_60")

    result = {
        "result_schema_version": 2,
        "experiment": {
            "group": "formal_main",
            "model": experiment["model"],
            "seed": experiment["seed"],
            "loss_profile": experiment["loss_profile"],
            "epochs": experiment["epochs"],
            "ablation": None,
        },
        "training": training_result,
        "formal_selection": formal_result,
        "checkpoint_schema_version": 2,
        "resume_contract_hash": contract_hash,
        "protocol_fingerprint": contract_hash,
        "protocol_hash": manifest["protocol_hash"],
        "calibration_release_hash": release.release_hash,
        "source_code_sha256": code_sha256(),
        "best_checkpoint_sha256": sha256_file(best_checkpoint),
        "resources": {
            "parameters": count_parameters(model),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "training_gpu_hours": training_seconds / 3600.0,
            "lade_additional_pretrain": lade_pretrain,
        },
        "tensorboard": tensorboard,
    }
    atomic_write_new_json(final_path, result)
    print(f"训练完成：{final_path}")
    return final_path

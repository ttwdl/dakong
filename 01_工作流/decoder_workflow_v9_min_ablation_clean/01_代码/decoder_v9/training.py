"""V9 本地单项训练：训练、固定验证、TensorBoard 与严格 checkpoint。

负责统一损失、反向传播、梯度裁剪、固定验证、TensorBoard 和逐 epoch 断点。
建议先看 ``run_training`` 掌握整体步骤，再看 ``train_model`` 的逐 epoch 细节。
训练张量约定为：measurement
``[B,1,H,W]``，calibrated_response 和 target ``[B,121,H,W]``。

不要改变损失调用、随机状态恢复、优化器 step 或 checkpoint 保存的先后顺序。
"""

from __future__ import annotations

import json
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn

from .checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    save_checkpoint,
    write_json,
)
from .contracts import make_run_version
from .data import capture_rng_state, move_batch, restore_rng_state, set_experiment_random_state
from .evaluation import evaluate_bank
from .experiment import (
    calibration_release,
    load_runtime_config,
    make_loaders,
    run_directory,
)
from .models import ReconstructionOutput, build_model
from .objectives import LOSS_NAMES, LOSS_PROFILES, LossReferences, normalized_core_loss, raw_components


# =============================================================================
# 1. TensorBoard：只记录训练和固定验证，不读取独立测试集
# =============================================================================


TENSORBOARD_LOG_SCHEMA_VERSION = 2


def _module_gradient_norm(module: nn.Module | None) -> float | None:
    if module is None:
        return None
    total, found = 0.0, False
    for parameter in module.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.float().square().sum())
            found = True
    return total ** 0.5 if found else None
TENSORBOARD_RELATIVE_PATH = "tensorboard"


class ResilientSummaryWriter:
    """TensorBoard 磁盘暂时不可写时停用日志，但不牺牲训练和 checkpoint。

    远端共享文件系统偶尔会在异步事件写入时返回 ``OSError``。TensorBoard 只是
    观察工具，不应因此让已经训练数十轮的模型退出；其他异常仍原样抛出。
    """

    def __init__(self, writer: Any):
        self._writer = writer
        self._enabled = True
        self._warning_printed = False

    def _warn_and_disable(self, error: OSError) -> None:
        self._enabled = False
        if not self._warning_printed:
            print(f"警告：TensorBoard 写入失败，后续日志已停用，训练和 checkpoint 继续：{error}")
            self._warning_printed = True

    def _call(self, method: str, *args: Any, **kwargs: Any) -> None:
        if not self._enabled:
            return
        try:
            getattr(self._writer, method)(*args, **kwargs)
        except OSError as error:
            self._warn_and_disable(error)

    def add_text(self, *args: Any, **kwargs: Any) -> None:
        self._call("add_text", *args, **kwargs)

    def add_custom_scalars(self, *args: Any, **kwargs: Any) -> None:
        self._call("add_custom_scalars", *args, **kwargs)

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        self._call("add_scalar", *args, **kwargs)

    def flush(self) -> None:
        self._call("flush")

    def close(self) -> None:
        try:
            self._writer.close()
        except OSError as error:
            self._warn_and_disable(error)
        self._enabled = False


def tensorboard_metadata(model: str, seed: int, group: str, profile: str, ablation: str | None) -> dict:
    """生成 TensorBoard 展示信息；它只影响日志标签，不参与数值计算。"""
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
    panel_title: str = "V9 local training",
) -> Any:
    """建立 TensorBoard writer；导入模块本身不要求本地安装 TensorBoard。"""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as error:
        raise RuntimeError("训练环境缺少 tensorboard；请按 requirements.txt 配置远端 decoder 环境") from error
    log_directory = Path(run_directory) / TENSORBOARD_RELATIVE_PATH
    log_directory.mkdir(parents=True, exist_ok=True)
    writer = ResilientSummaryWriter(
        SummaryWriter(log_dir=str(log_directory), purge_step=purge_step)
    )
    writer.add_text("run/panel_title", panel_title, 0)
    writer.add_custom_scalars({
        panel_title: {
            "训练总损失": ["Multiline", ["train/total_loss"]],
            "七项归一化损失": ["Multiline", [
                "loss/amplitude", "loss/shape", "loss/measurement",
                "loss/spectral_gradient", "loss/spatial_gradient", "loss/dark", "loss/phase",
            ]],
            "固定验证集重建质量": ["Multiline", [
                "validation/J", "validation/rmse", "validation/sam",
                "validation/rmse_dark", "validation/period_abs",
            ]],
            "训练进度": ["Multiline", ["progress/completed_percent", "progress/epoch_percent"]],
            "优化状态": ["Multiline", ["optimization/learning_rate", "optimization/gradient_norm_before_clip"]],
            "运行资源": ["Multiline", [
                "runtime/eta_hours", "runtime/epoch_seconds",
                "runtime/patches_per_second", "runtime/peak_memory_gb",
            ]],
        }
    })
    return writer


def close_writer(writer: Any | None) -> None:
    """刷新并关闭可选 TensorBoard writer，避免进程结束前丢失日志。"""
    if writer is not None:
        writer.flush()
        writer.close()


@dataclass(frozen=True)
class TrainingConfig:
    """训练循环实际使用的超参数。

    它控制学习率、warmup、有效 batch、固定 epoch 和验证间隔，不描述模型结构。
    V9 续训要求它与 checkpoint 逐项一致，否则立即停止。
    """
    learning_rate: float = 1e-4
    minimum_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    patches_per_epoch: int = 1024
    effective_batch_size: int = 4
    maximum_epochs: int = 100
    validation_interval: int = 5
    gradient_clip: float = 1.0
    use_bf16_amp: bool = True
    scheduler_name: str = "cosine"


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
    """计算 V9 当前 profile 的七项归一化损失组件。

    ``output.cube`` 与 target 为 ``[B,121,H,W]``，measurement 为
    ``[B,1,H,W]``；返回可反向传播的标量总损失和各项明细。修改这里会直接改变
    所有正式训练的优化目标。
    """
    total, details = normalized_core_loss(
        output.cube,
        batch["target"],
        batch["measurement"],
        batch["calibrated_response"],
        batch["metadata"],
        references,
        profile,
    )
    details["total"] = total
    return total, details


def component_gradient_shares(model: nn.Module, batch: dict, references: LossReferences, profile: str) -> dict[str, float]:
    """诊断七项损失各自产生的梯度占比；会额外前向，但不会更新参数。"""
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
    for name in LOSS_NAMES:
        weighted = components[name] * LOSS_PROFILES[profile][name] / (references.values[name] + 1e-8)
        gradients = torch.autograd.grad(weighted, parameters, retain_graph=True, allow_unused=True)
        norms[name] = math.sqrt(sum(float(gradient.detach().float().square().sum()) for gradient in gradients if gradient is not None))
    total = sum(norms.values())
    return {name: value / max(total, 1e-20) for name, value in norms.items()}


def _checkpoint_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    *,
    epoch: int,
    batch_cursor: int,
    history: list[dict],
    strict_best_j: float,
    epoch_loss_sum: float,
    epoch_batch_count: int,
    epoch_detail_sums: dict[str, float],
    optimizer_step: int,
    config: TrainingConfig,
    profile: str,
    loader_generator: torch.Generator | None,
    contract: dict[str, Any],
) -> dict:
    """组装可恢复训练所需的模型、优化器、进度、历史和随机状态。"""
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "history": history,
        "strict_best_j": strict_best_j,
        "epoch_loss_sum": epoch_loss_sum,
        "epoch_batch_count": epoch_batch_count,
        "epoch_detail_sums": epoch_detail_sums,
        "optimizer_step": optimizer_step,
        "training_config": asdict(config),
        "loss_profile": profile,
        "rng_state": capture_rng_state(loader_generator),
        "v9_contract": contract,
    }


def train_model(
    model: nn.Module,
    train_loader,
    validate: Callable[[nn.Module, bool], float | dict[str, float]],
    references: LossReferences,
    profile: str,
    run_version: str,
    run_directory: str | Path,
    config: TrainingConfig = TrainingConfig(),
    resume: bool = True,
    tensorboard_title: str = "V9 local training",
    tensorboard_step_offset: int = 0,
    contract: dict[str, Any] | None = None,
) -> dict:
    """训练一个已经构建好的模型直到固定最大 epoch。

    输入包括模型、训练 DataLoader、验证函数和结果目录；每个 batch 使用
    ``[B,1,H,W]`` measurement 与 ``[B,121,H,W]`` 响应，输出训练历史摘要，
    并写入 ``last.pt``；验证 ``J`` 创新低时写入 ``best.pt``。此函数没有早停。
    """
    if len(train_loader.dataset) != config.patches_per_epoch:
        raise RuntimeError(
            f"训练数据块数与当前设置不一致："
            f"dataset={len(train_loader.dataset)}, expected={config.patches_per_epoch}"
        )
    micro_batch = int(train_loader.batch_size or 1)
    contract = dict(contract or {})
    if config.effective_batch_size % micro_batch:
        raise RuntimeError("微批大小必须整除有效 batch=4")
    accumulation_steps = config.effective_batch_size // micro_batch
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    if config.scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(config.maximum_epochs - config.warmup_epochs, 1), eta_min=config.minimum_learning_rate
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=config.minimum_learning_rate
        )
    run_directory = Path(run_directory)
    checkpoint_path = run_directory / "last.pt"
    loader_generator = getattr(train_loader, "generator", None)
    start_epoch = 0
    start_cursor = 0
    history: list[dict] = []
    strict_best_j = float("inf")
    carried_loss_sum = 0.0
    carried_batch_count = 0
    carried_detail_sums: dict[str, float] = {}
    optimizer_step = 0
    writer = None
    if resume and checkpoint_path.is_file():
        expected_identity = str(contract["model_identity"])
        saved = load_checkpoint(checkpoint_path, run_version, expected_identity, device)
        if saved.get("training_config") != asdict(config):
            raise RuntimeError("checkpoint 的训练设置与当前 V9 合同不一致，禁止续训")
        if saved.get("v9_contract") != contract:
            raise RuntimeError("checkpoint 的标定/数据/源码合同与当前 V9 不一致，禁止续训")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        start_cursor = int(saved["batch_cursor"])
        history = saved["history"]
        strict_best_j = float(saved["strict_best_j"])
        carried_loss_sum = float(saved["epoch_loss_sum"])
        carried_batch_count = int(saved["epoch_batch_count"])
        carried_detail_sums = {name: float(value) for name, value in saved.get("epoch_detail_sums", {}).items()}
        optimizer_step = int(saved.get("optimizer_step", 0))
        restore_rng_state(saved["rng_state"], loader_generator)
    purge_step = tensorboard_step_offset + optimizer_step + 1 if optimizer_step else None
    writer = create_writer(run_directory, purge_step=purge_step, panel_title=tensorboard_title)
    session_started = time.perf_counter()
    session_start_step = optimizer_step
    steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_optimizer_steps = steps_per_epoch * config.maximum_epochs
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
        epoch_clip_count = 0
        epoch_optimizer_steps = 0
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
            stage_gradient_norms = {
                f"stage_{index}": _module_gradient_norm(stage)
                for index, stage in enumerate(model.stage_modules, 1)
            }
            auxiliary_gradient_norms = {
                name: _module_gradient_norm(getattr(model, name, None))
                for name in ("hypanet", "condition_encoder")
            }
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip))
            gradient_clipped = gradient_norm > config.gradient_clip
            epoch_clip_count += int(gradient_clipped)
            epoch_optimizer_steps += 1
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            event_step = tensorboard_step_offset + optimizer_step
            if optimizer_step % 5 == 0:
                writer.add_scalar("train/total_loss", float(loss.detach()), event_step)
                writer.add_scalar("optimization/learning_rate", optimizer.param_groups[0]["lr"], event_step)
                writer.add_scalar("optimization/gradient_norm_before_clip", gradient_norm, event_step)
                writer.add_scalar("optimization/gradient_clip_limit", config.gradient_clip, event_step)
                writer.add_scalar("optimization/gradient_clip_ratio", epoch_clip_count / max(epoch_optimizer_steps, 1), event_step)
                for stage_name, value in stage_gradient_norms.items():
                    if value is not None:
                        writer.add_scalar(f"gradient/{stage_name}_before_clip", value, event_step)
                for module_name, value in auxiliary_gradient_norms.items():
                    if value is not None:
                        writer.add_scalar(f"gradient/{module_name}_before_clip", value, event_step)
                for name in LOSS_NAMES:
                    writer.add_scalar(f"train_components/{name}", float(details[f"normalized_{name}"].detach()), event_step)
                epoch_percent = 100.0 * (batch_index + 1) / max(len(train_loader), 1)
                completed_percent = 100.0 * optimizer_step / max(total_optimizer_steps, 1)
                elapsed_seconds = time.perf_counter() - session_started
                session_steps = optimizer_step - session_start_step
                seconds_per_step = elapsed_seconds / max(session_steps, 1)
                remaining_steps = max(total_optimizer_steps - optimizer_step, 0)
                writer.add_scalar("progress/epoch_number", epoch + 1, event_step)
                writer.add_scalar("progress/epoch_percent", epoch_percent, event_step)
                writer.add_scalar("progress/completed_percent", completed_percent, event_step)
                writer.add_scalar("runtime/elapsed_hours", elapsed_seconds / 3600.0, event_step)
                writer.add_scalar("runtime/eta_hours", remaining_steps * seconds_per_step / 3600.0, event_step)
        row = {"epoch": epoch, "loss": epoch_loss_sum / max(epoch_batch_count, 1), "lr": optimizer.param_groups[0]["lr"]}
        epoch_step = tensorboard_step_offset + optimizer_step
        for name in LOSS_NAMES:
            writer.add_scalar(f"loss/{name}", epoch_detail_sums[f"normalized_{name}"] / max(epoch_batch_count, 1), epoch_step)
        # V9 合同固定每 5 轮验证；训练期间不读取独立测试集。
        should_validate = (epoch + 1) % config.validation_interval == 0
        improved = False
        if should_validate:
            validation_result = validate(model, True)
            validation_metrics = {"J": float(validation_result)} if not isinstance(validation_result, dict) else validation_result
            j_value = float(validation_metrics["J"])
            row["validation_J"] = j_value
            row["validation_metrics"] = {
                name: float(value) for name, value in validation_metrics.items()
            }
            validation_tags = {
                "J": "validation/J",
                "rmse": "validation/rmse",
                "sam": "validation/sam",
                "rmse_dark": "validation/rmse_dark",
                "period_abs": "validation/period_abs",
                "sam_coverage": "validation/sam_coverage",
                "measurement_residual": "validation/measurement_residual",
            }
            for name, tag in validation_tags.items():
                if name in validation_metrics:
                    writer.add_scalar(tag, float(validation_metrics[name]), epoch_step)
            for name, value in validation_metrics.items():
                if name.startswith(("stage_", "physical_stage_", "diagnostic/")):
                    writer.add_scalar(name, float(value), epoch_step)
            if j_value < strict_best_j:
                strict_best_j = j_value
                improved = True
            if epoch + 1 > config.warmup_epochs:
                if config.scheduler_name == "plateau":
                    scheduler.step(j_value)
        if config.scheduler_name == "cosine" and epoch + 1 > config.warmup_epochs:
            scheduler.step()
        history.append(row)
        epoch_seconds = time.perf_counter() - epoch_started
        writer.add_scalar("runtime/epoch_seconds", epoch_seconds, epoch_step)
        writer.add_scalar("runtime/patches_per_second", config.patches_per_epoch / max(epoch_seconds, 1e-9), epoch_step)
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else 0.0
        writer.add_scalar("runtime/peak_memory_gb", peak_memory_gb, epoch_step)
        writer.flush()
        checkpoint_state = _checkpoint_state(
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                batch_cursor=0,
                history=history,
                strict_best_j=strict_best_j,
                epoch_loss_sum=0.0,
                epoch_batch_count=0,
                epoch_detail_sums={},
                optimizer_step=optimizer_step,
                config=config,
                profile=profile,
                loader_generator=loader_generator,
                contract=contract,
            )
        model_identity = str(contract["model_identity"])
        save_checkpoint(checkpoint_path, checkpoint_state, run_version, model_identity)
        if improved:
            save_checkpoint(
                run_directory / "best.pt", checkpoint_state, run_version, model_identity
            )
        if epoch + 1 in set(contract.get("checkpoint_epochs", [50, 100, 150, 200])):
            save_checkpoint(
                run_directory / f"epoch{epoch + 1:04d}.pt",
                checkpoint_state,
                run_version,
                model_identity,
            )
      return {
          "status": "completed_fixed_epochs",
          "epochs": config.maximum_epochs,
          "best_j": strict_best_j,
          "last_j": history[-1].get("validation_J"),
          "optimizer_step": optimizer_step,
      }
    finally:
        close_writer(writer)


# =============================================================================
# 6. 单项正式实验入口：把加载、训练、best.pt 和正式评估串起来
# =============================================================================


def run_training(experiment: dict) -> Path:
    """训练用户在设置文件中选定的一个 V9 本地任务，不读取独立测试集。"""
    if not torch.cuda.is_available():
        raise RuntimeError("V9 本地训练必须使用 CUDA GPU")
    release = calibration_release(experiment["calibration_release"])
    experiment = {**experiment, "calibration_release_id": release.release_id}
    output_directory = run_directory(experiment)
    completion_path = output_directory / "training_completed.json"
    if completion_path.is_file():
        print(f"该任务已经完成固定训练：{completion_path}")
        return completion_path

    _, references = load_runtime_config(experiment)
    set_experiment_random_state(experiment["seed"])
    model = build_model(experiment["variant"], int(experiment["seed"])).to("cuda")
    training_config = TrainingConfig(
        learning_rate=float(experiment["initial_learning_rate"]),
        minimum_learning_rate=float(experiment["minimum_learning_rate"]),
        warmup_epochs=int(experiment["warmup_epochs"]),
        maximum_epochs=experiment["epochs"],
        patches_per_epoch=experiment["patches_per_epoch"],
        effective_batch_size=experiment["effective_batch_size"],
        validation_interval=int(experiment["validation_interval"]),
        use_bf16_amp=bool(experiment["use_bf16"]),
        scheduler_name=experiment.get("scheduler_name", "cosine"),
    )
    run_version = make_run_version(experiment)
    loaders = make_loaders(experiment)

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest().upper()

    project_root = Path(__file__).resolve().parents[2]
    run_data = project_root / "02_配置" / "运行数据"
    model_source_root = project_root / "01_代码" / "decoder_v9" / "models"
    model_source_names = (
        "v9_model.py",
        "ablation_models.py",
        "strict_sensing_aligned.py",
        "calibrated_spatial_spectral_lite.py",
        "common_blocks.py",
    )
    workflow_source_names = (
        "calibration.py",
        "checkpoint.py",
        "contracts.py",
        "data.py",
        "evaluation.py",
        "experiment.py",
        "physical_config.py",
        "training.py",
    )
    decoder_source_root = project_root / "01_代码" / "decoder_v9"
    contract = {
        "project_version": experiment["project_version"],
        "experiment_version": experiment["experiment_version"],
        "model": experiment["model"],
        "seed": int(experiment["seed"]),
        "noise_mode": experiment["noise_mode"],
        "micro_batch_size": int(experiment["micro_batch_size"]),
        "effective_batch_size": int(experiment["effective_batch_size"]),
        "augmentation": experiment["augmentation"],
        "model_source_files_sha256": {
            name: sha256(model_source_root / name) for name in model_source_names
        },
        "workflow_source_files_sha256": {
            name: sha256(decoder_source_root / name) for name in workflow_source_names
        },
        "settings_source_sha256": sha256(project_root / "00_消融设置.py"),
        "model_contract": "v9_minimum_phi_factorial_slot16_softmax",
        "model_identity": experiment["model_identity"],
        "suite": experiment["experiment_version"],
        "variant": experiment["variant"],
        "convolution_variant": experiment["convolution_variant"],
        "ablation": experiment["ablation"],
        "phi_in_hqs": experiment["phi_in_hqs"],
        "phi_in_prior": experiment["phi_in_prior"],
        "phi_in_spatial_qk": experiment["phi_in_spatial_qk"],
        "phi_in_spectral_qk": experiment["phi_in_spectral_qk"],
        "spatial_qk_fusion": experiment["spatial_qk_fusion"],
        "spatial_qk_input_multiplier": experiment["spatial_qk_input_multiplier"],
        "spectral_attention": experiment["spectral_attention"],
        "spectral_qk_input_width": experiment["spectral_qk_input_width"],
        "spectral_qk_width": experiment["spectral_qk_width"],
        "spectral_relation_shape": experiment["spectral_relation_shape"],
        "spectral_qk_normalization": experiment["spectral_qk_normalization"],
        "spectral_value_normalization": experiment["spectral_value_normalization"],
        "spectral_ffn": experiment["spectral_ffn"],
        "spectral_memory": experiment["spectral_memory"],
        "relation_phi_scaling": experiment["relation_phi_scaling"],
        "relation_phi_reference_kind": experiment["relation_phi_reference_kind"],
        "relation_phi_reference": experiment["relation_phi_reference"],
        "phi_in_hqs_form": experiment["phi_in_hqs_form"],
        "phi_in_qk_form": experiment["phi_in_qk_form"],
        "spectral_branch_scale_control": experiment["spectral_branch_scale_control"],
        "spatial_branch": experiment["spatial_branch"],
        "spectral_branch": experiment["spectral_branch"],
        "loss_b_shape_norm_stabilization": experiment["loss_b_shape_norm_stabilization"],
        "charbonnier_form": experiment["charbonnier_form"],
        "charbonnier_epsilon": experiment["charbonnier_epsilon"],
        "measurement_reference_kind": experiment["measurement_reference_kind"],
        "loss_objective_sha256": sha256(project_root / "01_代码" / "decoder_v9" / "objectives.py"),
        "checkpoint_epochs": experiment["checkpoint_epochs"],
        "calibration_manifest_sha256": sha256(Path(experiment["calibration_release"]) / "calibration_manifest.json"),
        "dataset_split_manifest_sha256": sha256(run_data / "训练位置计划_patch256_dynamic_v9.json"),
        "validation_bank_sha256": sha256(run_data / "验证位置_patch256_three_noise_v9.json"),
        "loss_reference_sha256": sha256(run_data / "损失参考值_patch256_v9.json"),
        "training_purpose": experiment["training_purpose"],
    }
    configuration_record = {
        "effective_configuration": experiment,
        "run_version": run_version,
        "v9_contract": contract,
    }
    configuration_path = output_directory / "effective_configuration.json"
    if configuration_path.is_file():
        observed = json.loads(configuration_path.read_text(encoding="utf-8"))
        if observed != configuration_record:
            raise RuntimeError(f"结果目录已有不同 V9 合同，禁止覆盖：{configuration_path}")
    else:
        write_json(configuration_path, configuration_record)

    def validate(current_model: torch.nn.Module, _subset: object) -> dict:
        """每五轮使用固定验证集；Clean=100，Mixed=三档共300。"""
        _, report = evaluate_bank(
            current_model,
            loaders["validation"],
            experiment["noise_mode"] == "none",
            "validation_best_100",
        )
        metrics = {
            "J": report["J"],
            "rmse": report["values"]["rmse"],
            "sam": report["values"]["sam"],
            "rmse_dark": report["values"]["rmse_dark"],
            "period_abs": report["values"]["period_abs"],
            "sam_coverage": report["sam_coverage"],
            "measurement_residual": report["measurement_residual"],
        }
        for family, prefix in (("stage_metrics", "stage"), ("physical_stage_metrics", "physical_stage")):
            for stage, values in report[family].items():
                for name, value in values.items():
                    metrics[f"{prefix}_{stage}/{name}"] = value
        for name, value in report["stage_diagnostics"].items():
            metrics[f"diagnostic/{name}"] = value
        return metrics

    tensorboard = tensorboard_metadata(
        experiment["model"],
        experiment["seed"],
        "research",
        experiment["loss_profile"],
        None,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    training_result = train_model(
        model,
        loaders["train"],
        validate,
        references,
        experiment["loss_profile"],
        run_version,
        output_directory,
        training_config,
        tensorboard_title=tensorboard["panel_title"],
        tensorboard_step_offset=0,
        contract=contract,
    )
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start_time

    result = {
        "result_schema_version": 1,
        "completion_identity": "local_training_and_fixed_validation_only",
        "experiment": experiment,
        "training": training_result,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_version": run_version,
        "model_identity": experiment["model_identity"],
        "training_purpose": experiment["training_purpose"],
        "calibration_release_id": release.release_id,
        "v9_contract": contract,
        "resources": {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "training_gpu_hours": training_seconds / 3600.0,
        },
        "tensorboard": tensorboard,
        "independent_test_read": False,
        "scientific_conclusion_allowed": False,
    }
    write_json(completion_path, result)
    print(f"固定200轮训练完成；独立测试尚未执行：{completion_path}")
    return completion_path


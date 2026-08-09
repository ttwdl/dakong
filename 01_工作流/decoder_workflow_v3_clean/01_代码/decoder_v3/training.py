"""把一项实验从模型建立、训练、checkpoint 一直运行到正式评估。

负责统一损失、反向传播、梯度裁剪、固定验证、TensorBoard 和逐 epoch 断点。
LADE-DUN 独有第一阶段在 ``lade_training.py``。建议先看 ``run_training`` 掌握
七个大步骤，再看 ``train_model`` 的逐 epoch 细节。训练张量约定为：measurement
``[B,1,H,W]``，calibrated_response 和 target ``[B,121,H,W]``。

不要改变损失调用、随机状态恢复、优化器 step 或 checkpoint 保存的先后顺序。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn

from .checkpoint import load_checkpoint, save_checkpoint, write_json
from .data import capture_rng_state, move_batch, restore_rng_state, set_experiment_random_state
from .evaluation import evaluate_bank
from .experiment import (
    calibration_release,
    load_runtime_config,
    make_formal_loaders,
    make_loaders,
    result_root,
)
from .models import FullCPGRDLUF, FullHerosNet, FullLADEDUN, FullMAUNX, build_model, count_parameters
from .objectives import LOSS_NAMES, LOSS_PROFILES, LossReferences, charbonnier, cosine_shape_loss, normalized_core_loss, raw_components
from .imaging_physics import ReconstructionOutput, physical_initial


# =============================================================================
# 1. TensorBoard：只记录训练过程，正式结果仍以 final_summary.json 为准
# =============================================================================


TENSORBOARD_LOG_SCHEMA_VERSION = 2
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
    panel_title: str = "K16 V3 logical run",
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
            "训练总损失": ["Multiline", ["train/total_loss", "phase2/total_loss"]],
            "七项归一化损失": ["Multiline", [
                "loss/amplitude", "loss/shape", "loss/measurement",
                "loss/spectral_gradient", "loss/spatial_gradient", "loss/dark", "loss/phase",
            ]],
            "checkpoint-40 重建质量": ["Multiline", [
                "validation/checkpoint_40_J", "validation/rmse", "validation/sam",
                "validation/rmse_dark", "validation/period_abs",
            ]],
            "训练进度": ["Multiline", ["progress/completed_percent", "progress/epoch_percent"]],
            "优化状态": ["Multiline", ["optimization/learning_rate", "optimization/gradient_norm_before_clip"]],
            "运行资源": ["Multiline", [
                "runtime/eta_hours", "runtime/epoch_seconds",
                "runtime/patches_per_second", "runtime/peak_memory_gb",
            ]],
            "网络专用附加损失": ["Multiline", [
                "extra/heros_stage_5_amplitude", "extra/heros_stage_6_amplitude",
                "extra/lade_latent_alignment", "extra/cpg_bounded_correction",
                "phase1/reconstruction_loss", "phase1/diffusion_loss",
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
    修改后建议增加实验版本；断点恢复会提示差异，但不会设置人为门禁。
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
    scheduler_name: str = "plateau"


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
    """计算公共七项损失及模型专用附加项。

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
    if isinstance(model, FullMAUNX) and getattr(model, "use_late_stage_auxiliary", False):
        auxiliary = []
        weights = (1.0, 2.0, 3.0, 4.0, 5.0)
        for stage_output, weight in zip(output.stage_outputs[-5:], weights):
            amplitude = charbonnier(stage_output - batch["target"]) / (references.values["amplitude"] + 1e-8)
            shape = cosine_shape_loss(stage_output, batch["target"]) / (references.values["shape"] + 1e-8)
            auxiliary.append(weight * (0.67 * amplitude + 0.33 * shape))
        auxiliary_loss = torch.stack(auxiliary).sum() / sum(weights)
        total = total + 0.2 * auxiliary_loss
        details["maun_x_late_stage_auxiliary"] = auxiliary_loss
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
    for name, weight in zip(LOSS_NAMES, LOSS_PROFILES[profile]):
        weighted = components[name] * weight / (references.values[name] + 1e-8)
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
    tensorboard_title: str = "K16 V3 logical run",
    tensorboard_step_offset: int = 0,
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
        saved = load_checkpoint(checkpoint_path, run_version, device)
        if saved.get("training_config") != asdict(config):
            print("提示：checkpoint 中的训练设置与当前设置不同，将恢复已有优化状态继续运行。新设置建议使用新的实验版本。")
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
                writer.add_scalar("optimization/gradient_norm_before_clip", gradient_norm, event_step)
                writer.add_scalar("optimization/gradient_clip_limit", config.gradient_clip, event_step)
                for name in LOSS_NAMES:
                    writer.add_scalar(f"train_components/{name}", float(details[f"normalized_{name}"].detach()), event_step)
                if "maun_x_late_stage_auxiliary" in details:
                    writer.add_scalar(
                        "train_extra/maun_x_late_stage_auxiliary",
                        float(details["maun_x_late_stage_auxiliary"].detach()),
                        event_step,
                    )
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
        extra_tags = {
            "heros_stage_5_amplitude": "extra/heros_stage_5_amplitude",
            "heros_stage_6_amplitude": "extra/heros_stage_6_amplitude",
            "lade_latent_alignment_gamma_1": "extra/lade_latent_alignment",
            "cpg_all_stage_bounded_correction_regularizer": "extra/cpg_bounded_correction",
            "maun_x_late_stage_auxiliary": "extra/maun_x_late_stage_auxiliary",
        }
        for detail_name, tag in extra_tags.items():
            if detail_name in epoch_detail_sums:
                writer.add_scalar(tag, epoch_detail_sums[detail_name] / max(epoch_batch_count, 1), epoch_step)
        # 新实验第 1 轮验证；旧断点若还没有 best.pt，也会在恢复后的首轮补一次。
        should_validate = (
            not math.isfinite(strict_best_j)
            or (epoch + 1) % config.validation_interval == 0
        )
        if should_validate:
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
                        "optimizer_step": optimizer_step,
                    },
                    run_version,
                )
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
                epoch_loss_sum=0.0,
                epoch_batch_count=0,
                epoch_detail_sums={},
                optimizer_step=optimizer_step,
                config=config,
                profile=profile,
                loader_generator=loader_generator,
            ),
            run_version,
        )
      return {"status": "completed_fixed_epochs", "epochs": config.maximum_epochs, "best_j": strict_best_j, "last_j": history[-1].get("checkpoint_40_J"), "optimizer_step": optimizer_step}
    finally:
        close_writer(writer)


# =============================================================================
# 6. 单项正式实验入口：把加载、训练、best.pt 和正式评估串起来
# =============================================================================


def run_directory(experiment: dict) -> Path:
    """按项目版本、实验版本、模型和种子隔离结果。"""
    project = experiment.get("project_version", "0.1.0")
    version = experiment.get("experiment_version", "exp001")
    return result_root() / project / version / experiment["model"] / f"seed{experiment['seed']}"


def run_training(experiment: dict) -> Path:
    """按照七个明确步骤训练 ``00_实验设置.py`` 选定的一项实验。

    本地编号脚本与远端 Slurm 都调用这里。输入是普通实验字典；输出为种子结果
    目录，并在其中保存 checkpoint、TensorBoard 和正式验证摘要。需要 CUDA。
    """
    # 第 1 步：检查 GPU。失败时尚未创建任何正式结果。
    if not torch.cuda.is_available():
        raise RuntimeError("正式训练必须在 CUDA GPU 上运行。本地请先运行 01_检查V3Clean.py。")

    # 第 2 步：加载当前版本指定的标定输入。
    release = calibration_release(experiment["calibration_release"])
    experiment = {**experiment, "calibration_release_id": release.release_id}
    output_directory = run_directory(experiment)
    final_path = output_directory / "final_summary.json"
    if final_path.is_file():
        print(f"该实验已经完成：{final_path}")
        return final_path

    # 第 3 步：建立运行配置、模型和 DataLoader。
    _, references = load_runtime_config()
    set_experiment_random_state(experiment["seed"])
    model = build_model(experiment["model"]).to("cuda")
    training_config = TrainingConfig(
        maximum_epochs=experiment["epochs"],
        patches_per_epoch=experiment["patches_per_epoch"],
        effective_batch_size=experiment["effective_batch_size"],
        scheduler_name=experiment.get("scheduler_name", "plateau"),
    )
    run_version = f"{experiment.get('project_version', '0.1.0')}/{experiment.get('experiment_version', 'exp001')}"
    loaders = make_loaders(experiment)

    # 第 4 步：记录本次设置；旧设置只提示，不阻止继续研究。
    configuration_record = {
        "effective_configuration": experiment,
        "run_version": run_version,
    }
    configuration_path = output_directory / "effective_configuration.json"
    if configuration_path.is_file():
        observed = json.loads(configuration_path.read_text(encoding="utf-8"))
        if observed.get("effective_configuration") != experiment:
            print(f"警告：结果目录已有不同设置，将继续使用当前代码：{configuration_path}")
    else:
        write_json(configuration_path, configuration_record)

    def validate(current_model: torch.nn.Module, _subset: object) -> dict:
        """第 1 轮先验证一次，之后每五轮使用同一固定 checkpoint-40 验证集。"""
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
        "research",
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
            run_version,
            output_directory,
            references,
            epochs=20,
            tensorboard_title=tensorboard["panel_title"],
        )

    # 第 6 步：执行统一训练，已有断点版本不同只提示。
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
        tensorboard_step_offset=0 if lade_pretrain is None else int(lade_pretrain["optimizer_step"]),
    )
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start_time

    # 第 7 步：加载 best.pt，在验证 bank 上评估并写 final_summary.json。
    best_checkpoint = output_directory / "best.pt"
    saved = load_checkpoint(best_checkpoint, run_version, torch.device("cuda"))
    model.load_state_dict(saved["model"])
    formal_accurate, formal_calibrated = make_formal_loaders()
    _, formal_result = evaluate_bank(model, formal_accurate, formal_calibrated, False, "formal_selection_60")

    result = {
        "result_schema_version": 2,
        "experiment": {
            "group": "research",
            "model": experiment["model"],
            "seed": experiment["seed"],
            "loss_profile": experiment["loss_profile"],
            "epochs": experiment["epochs"],
            "ablation": None,
        },
        "training": training_result,
        "formal_selection": formal_result,
        "checkpoint_schema_version": 3,
        "run_version": run_version,
        "calibration_release_id": release.release_id,
        "resources": {
            "parameters": count_parameters(model),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "training_gpu_hours": training_seconds / 3600.0,
            "lade_additional_pretrain": lade_pretrain,
        },
        "tensorboard": tensorboard,
    }
    write_json(final_path, result)
    print(f"训练完成：{final_path}")
    return final_path

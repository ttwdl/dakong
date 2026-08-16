"""V10 五阶段物理展开模型。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import Tensor, nn

from .contracts import SEED, SPECTRAL_BASIS_RANK, STAGE_COUNT, WAVELENGTHS
from .physics import HyPaNet, SystemMetadata, check_inputs, hqs_data_update, physical_initial
from .stage import V10Stage


@dataclass
class V10Output:
    cube: Tensor
    stage_outputs: list[Tensor]
    physical_outputs: list[Tensor]
    basis_states: list[Tensor]
    coefficient_states: list[Tensor]
    coefficient_updates: list[Tensor]
    psi_states: list[Tensor]
    orthogonal_residual_states: list[Tensor]
    orthogonal_residual_updates: list[Tensor]
    phi_perp_states: list[Tensor]
    alphas: Tensor
    diagnostics: list[dict[str, Tensor]]

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)


def _load_basis_contract(path: str | Path) -> tuple[Tensor, Tensor, Tensor, str, str]:
    anchor_path = Path(path)
    if not anchor_path.is_file():
        raise FileNotFoundError(f"找不到训练集光谱基锚点，V10 拒绝随机回退：{anchor_path}")
    with np.load(anchor_path, allow_pickle=False) as data:
        required = {"E_anchor", "x_rms_reference", "anchor_residual_rms_ref"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"锚点缺少固定描述参考字段：{missing}")
        anchor = torch.from_numpy(np.asarray(data["E_anchor"], dtype=np.float32))
        x_reference = torch.from_numpy(np.asarray(data["x_rms_reference"], dtype=np.float32))
        residual_reference = torch.from_numpy(np.asarray(data["anchor_residual_rms_ref"], dtype=np.float32))
        sampling_contract = str(data["sampling_contract"].item()) if "sampling_contract" in data.files else ""
    if anchor.shape != (WAVELENGTHS, SPECTRAL_BASIS_RANK):
        raise ValueError("E_anchor 必须为 [121,16]")
    if x_reference.shape != (WAVELENGTHS,) or residual_reference.shape != (WAVELENGTHS,):
        raise ValueError("descriptor reference 必须为两个 [121] 向量")
    if float((anchor.T @ anchor - torch.eye(SPECTRAL_BASIS_RANK)).abs().max()) > 1e-5:
        raise ValueError("E_anchor 不是合格的正交基")
    if bool((x_reference <= 0).any()) or bool((residual_reference <= 0).any()):
        raise ValueError("descriptor reference 必须严格为正")
    if not sampling_contract:
        raise ValueError("锚点缺少 sampling_contract")
    content_hash = hashlib.sha256()
    for tensor in (anchor, x_reference, residual_reference):
        content_hash.update(tensor.contiguous().numpy().tobytes())
    content_hash.update(sampling_contract.encode("utf-8"))
    return anchor, x_reference, residual_reference, content_hash.hexdigest(), sampling_contract


class V10Model(nn.Module):
    def __init__(self, seed: int = SEED, basis_path: str | Path | None = None, device=None):
        super().__init__()
        if basis_path is None:
            raise ValueError("V10 必须显式提供 basis_path，不允许随机生成锚点")
        anchor, x_reference, residual_reference, anchor_sha256, sampling_contract = _load_basis_contract(basis_path)
        self.seed = int(seed)
        self.basis_path = str(Path(basis_path).resolve())
        self.basis_anchor_sha256 = anchor_sha256
        self.basis_sampling_contract = sampling_contract
        # fork_rng 保证构造模型不会推进调用者的随机数流。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.hyper_parameter_net = HyPaNet(stages=STAGE_COUNT)
            self.stages = nn.ModuleList([
                V10Stage(x_reference, residual_reference, use_memory=index > 0)
                for index in range(STAGE_COUNT)
            ])
        self.register_buffer("basis_anchor", anchor)
        self.register_buffer("x_descriptor_reference", x_reference)
        self.register_buffer("residual_descriptor_reference", residual_reference)
        if device is not None:
            self.to(device)

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata,
                collect_diagnostics: bool = False) -> V10Output:
        check_inputs(measurement, calibrated_response, metadata)
        batch = measurement.shape[0]
        alphas = self.hyper_parameter_net(measurement, calibrated_response)
        previous_output = physical_initial(measurement, calibrated_response, metadata)
        basis = self.basis_anchor.to(measurement.dtype).unsqueeze(0).expand(batch, -1, -1)
        stage_outputs, physical_outputs, basis_states = [], [], []
        coefficient_states, coefficient_updates, psi_states, diagnostics = [], [], [], []
        orthogonal_residual_states, orthogonal_residual_updates, phi_perp_states = [], [], []

        for index, stage in enumerate(self.stages):
            physical_cube = hqs_data_update(
                previous_output, measurement, calibrated_response, metadata, alphas[:, index])
            result = stage(physical_cube, basis, calibrated_response,
                           None if index == 0 else previous_output,
                           collect_diagnostics=collect_diagnostics)
            previous_output = result["cube"]
            basis = result["basis"]
            physical_outputs.append(physical_cube)
            stage_outputs.append(previous_output)
            basis_states.append(basis)
            coefficient_states.append(result["coefficients"])
            coefficient_updates.append(result["coefficient_update"])
            psi_states.append(result["psi"])
            orthogonal_residual_states.append(result["orthogonal_residual_state"])
            orthogonal_residual_updates.append(result["orthogonal_residual_update"])
            phi_perp_states.append(result["phi_perp"])
            diagnostics.append(result["diagnostics"])
        return V10Output(previous_output, stage_outputs, physical_outputs, basis_states,
                         coefficient_states, coefficient_updates, psi_states,
                         orthogonal_residual_states, orthogonal_residual_updates,
                         phi_perp_states, alphas, diagnostics)

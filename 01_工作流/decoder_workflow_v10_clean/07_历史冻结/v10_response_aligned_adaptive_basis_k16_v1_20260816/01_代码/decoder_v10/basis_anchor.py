"""只用训练集生成 rank-16 锚点和 BasisRefiner 固定尺度参考。"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np

from .contracts import SEED, SPECTRAL_BASIS_RANK, WAVELENGTHS, X_REFERENCE


def _fix_eigenvector_sign(vectors: np.ndarray) -> np.ndarray:
    fixed = vectors.copy()
    for column in range(fixed.shape[1]):
        pivot = int(np.argmax(np.abs(fixed[:, column])))
        if fixed[pivot, column] < 0:
            fixed[:, column] *= -1
    return fixed


def _source_manifest_sha256(scene_paths: list[Path]) -> str:
    manifest = scene_paths[0].parent / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"找不到 ICVL 缓存 manifest：{manifest}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def build_anchor(scene_paths, output_path, samples_per_scene: int = 512, seed: int = SEED):
    paths = [Path(path) for path in scene_paths]
    if len(paths) != 162:
        raise ValueError(f"锚点必须严格读取 162 个训练场景，实际为 {len(paths)}")
    if samples_per_scene != 512:
        raise ValueError("V10 v1 固定每个训练场景抽取 512 个像素")

    rng = np.random.default_rng(seed)
    gram = np.zeros((WAVELENGTHS, WAVELENGTHS), dtype=np.float64)
    x_square_sum = np.zeros(WAVELENGTHS, dtype=np.float64)
    selected_indices: list[np.ndarray] = []
    count = 0
    for path in paths:
        cube = np.load(path, mmap_mode="r")
        if cube.ndim != 3 or cube.shape[-1] != WAVELENGTHS:
            raise ValueError(f"场景必须为 [H,W,121]，实际为 {cube.shape}: {path}")
        flat = cube.reshape(-1, WAVELENGTHS)
        indices = rng.choice(flat.shape[0], samples_per_scene, replace=False)
        selected_indices.append(indices)
        spectra = np.asarray(flat[indices], dtype=np.float64) / X_REFERENCE
        gram += spectra.T @ spectra
        x_square_sum += np.square(spectra).sum(axis=0)
        count += spectra.shape[0]

    eigenvalues, eigenvectors = np.linalg.eigh(gram / count)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = _fix_eigenvector_sign(eigenvectors[:, order])
    anchor = eigenvectors[:, :SPECTRAL_BASIS_RANK]

    residual_square_sum = np.zeros(WAVELENGTHS, dtype=np.float64)
    for path, indices in zip(paths, selected_indices):
        flat = np.load(path, mmap_mode="r").reshape(-1, WAVELENGTHS)
        spectra = np.asarray(flat[indices], dtype=np.float64) / X_REFERENCE
        reconstruction = (spectra @ anchor) @ anchor.T
        residual_square_sum += np.square(spectra - reconstruction).sum(axis=0)

    x_rms_reference = np.sqrt(x_square_sum / count).clip(1e-8)
    anchor_residual_rms_ref = np.sqrt(residual_square_sum / count).clip(1e-8)
    energy = float(eigenvalues[:SPECTRAL_BASIS_RANK].sum() / max(eigenvalues.sum(), 1e-30))
    source_sha256 = _source_manifest_sha256(paths)
    sampling_contract = {
        "train_scene_count": 162,
        "samples_per_scene": 512,
        "sampling_seed": int(seed),
        "x_reference": X_REFERENCE,
        "mean_centered": False,
        "validation_or_test_used": False,
    }
    scene_manifest = [path.name for path in paths]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        E_anchor=anchor.astype(np.float32),
        eigenvalues=eigenvalues.astype(np.float64),
        rank16_energy_fraction=np.float64(energy),
        x_rms_reference=x_rms_reference.astype(np.float32),
        anchor_residual_rms_ref=anchor_residual_rms_ref.astype(np.float32),
        x_reference=np.float64(X_REFERENCE),
        train_scene_manifest=np.asarray(scene_manifest),
        source_cache_manifest_sha256=np.asarray(source_sha256),
        sampling_contract=np.asarray(json.dumps(sampling_contract, ensure_ascii=False, sort_keys=True)),
    )
    report = {
        "artifact": str(output.resolve()),
        "rank": SPECTRAL_BASIS_RANK,
        "rank16_energy_fraction": energy,
        "orthogonality_max_error": float(np.abs(anchor.T @ anchor - np.eye(SPECTRAL_BASIS_RANK)).max()),
        "source_cache_manifest_sha256": source_sha256,
        "sampling_contract": sampling_contract,
        "train_scene_manifest": scene_manifest,
    }
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_anchor(path):
    with np.load(path, allow_pickle=False) as data:
        anchor = np.asarray(data["E_anchor"], dtype=np.float32)
    if anchor.shape != (WAVELENGTHS, SPECTRAL_BASIS_RANK):
        raise ValueError("锚点尺寸错误")
    return anchor

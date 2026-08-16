"""读取并验证 V10 自己目录中的冻结 256x256 标定 release。"""
from pathlib import Path
import hashlib
import json
import numpy as np

from .contracts import RELATION_PHI_REFERENCE, WAVELENGTHS


class CalibrationRelease:
    def __init__(self, root):
        self.root = Path(root)
        manifest_path = self.root / "calibration_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"找不到 V10 标定清单：{manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for filename, expected in self.manifest.get("files", {}).items():
            path = self.root / filename
            if not path.is_file():
                raise FileNotFoundError(f"标定文件缺失：{path}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"标定文件哈希不匹配：{filename}")
        self.response = np.load(self.root / "phi_calibrated.npy", mmap_mode="r")
        self.uncertainty = np.load(self.root / "calibration_uncertainty.npy", mmap_mode="r")
        self.valid_mask = np.load(self.root / "valid_pixel_mask.npy", mmap_mode="r").astype(bool)
        self.bad_mask = np.load(self.root / "bad_pixel_mask.npy", mmap_mode="r").astype(bool)
        self.geometry = json.loads((self.root / "chip_geometry.json").read_text(encoding="utf-8"))
        if self.response.shape != (WAVELENGTHS, 256, 256):
            raise ValueError("标定响应必须为 [121,256,256]")
        if self.uncertainty.shape != self.response.shape:
            raise ValueError("calibration uncertainty 必须与 Phi 同尺寸")
        if self.valid_mask.shape != (256, 256) or self.bad_mask.shape != (256, 256):
            raise ValueError("valid/bad mask 必须为 [256,256]")
        if int(self.bad_mask.sum()) != 64 or not np.array_equal(self.valid_mask, ~self.bad_mask):
            raise ValueError("V10 冻结标定必须包含 64 个坏像素且 valid/bad 互补")
        if np.any(np.asarray(self.response)[:, self.bad_mask] != 0):
            raise ValueError("坏像素处的 raw Phi 必须严格为零")
        rms = float(np.sqrt(np.square(np.asarray(self.response)[:, self.valid_mask], dtype=np.float64).mean()))
        if abs(rms - RELATION_PHI_REFERENCE) > 1e-7:
            raise ValueError(f"Phi 固定 RMS 与合同不一致：{rms}")
        self.relation_phi_rms = rms


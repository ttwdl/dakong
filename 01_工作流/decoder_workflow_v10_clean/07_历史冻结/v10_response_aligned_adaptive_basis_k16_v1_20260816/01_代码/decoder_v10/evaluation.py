"""V10 验证指标：固定 data range、逐像素 SAM 和逐波段局部 SSIM。"""
import math
import torch
from torch import Tensor
from torch.nn import functional as F

from .objectives import full_phase_loss, valid_spatial_mask
from .physics import forward_operator


def rmse(prediction: Tensor, target: Tensor) -> Tensor:
    return (prediction.float() - target.float()).square().mean().sqrt()


def sam_degrees(prediction: Tensor, target: Tensor, raw_phi: Tensor) -> Tensor:
    cosine = F.cosine_similarity(prediction.float(), target.float(), dim=1, eps=1e-8)
    angles = torch.acos(cosine.clamp(-1 + 1e-7, 1 - 1e-7)) * (180.0 / math.pi)
    return angles[valid_spatial_mask(raw_phi)].mean()


def psnr(prediction: Tensor, target: Tensor, data_range: float = 1.0) -> Tensor:
    error = (prediction.float() - target.float()).square().mean().clamp_min(1e-12)
    return 10.0 * torch.log10(torch.as_tensor(data_range * data_range, device=error.device) / error)


def mean_band_ssim(prediction: Tensor, target: Tensor, data_range: float = 1.0,
                   window_size: int = 11, sigma: float = 1.5) -> Tensor:
    prediction, target = prediction.float(), target.float()
    coordinates = torch.arange(window_size, device=prediction.device, dtype=torch.float32) - window_size // 2
    gaussian = torch.exp(-coordinates.square() / (2 * sigma * sigma)); gaussian /= gaussian.sum()
    kernel_2d = gaussian[:, None] * gaussian[None, :]
    channels = prediction.shape[1]
    kernel = kernel_2d.expand(channels, 1, window_size, window_size).contiguous()
    padding = window_size // 2
    def local_mean(value: Tensor) -> Tensor:
        return F.conv2d(F.pad(value, (padding,) * 4, mode="reflect"), kernel, groups=channels)
    mean_x, mean_y = local_mean(prediction), local_mean(target)
    variance_x = (local_mean(prediction.square()) - mean_x.square()).clamp_min(0)
    variance_y = (local_mean(target.square()) - mean_y.square()).clamp_min(0)
    covariance = local_mean(prediction * target) - mean_x * mean_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    numerator = (2 * mean_x * mean_y + c1) * (2 * covariance + c2)
    denominator = (mean_x.square() + mean_y.square() + c1) * (variance_x + variance_y + c2)
    return (numerator / denominator.clamp_min(1e-12)).mean()


def dark_quartile_rmse(prediction: Tensor, target: Tensor) -> Tensor:
    energy = target.float().square().mean(dim=1).sqrt()
    thresholds = torch.quantile(energy.flatten(1), 0.25, dim=1)
    mask = energy <= thresholds[:, None, None]
    pixel_error = (prediction.float() - target.float()).square().mean(dim=1)
    return pixel_error[mask].mean().sqrt()


def evaluate_output(output, target: Tensor, measurement: Tensor, raw_phi: Tensor, metadata) -> dict[str, float]:
    prediction = output.cube
    measurement_residual = rmse(forward_operator(prediction, raw_phi, metadata), measurement)
    return {
        "rmse": float(rmse(prediction, target).detach()),
        "sam": float(sam_degrees(prediction, target, raw_phi).detach()),
        "psnr": float(psnr(prediction, target).detach()),
        "ssim": float(mean_band_ssim(prediction, target).detach()),
        "rmse_dark": float(dark_quartile_rmse(prediction, target).detach()),
        "phase_abs": float(full_phase_loss(prediction, target, metadata).detach()),
        "measurement_residual": float(measurement_residual.detach()),
    }

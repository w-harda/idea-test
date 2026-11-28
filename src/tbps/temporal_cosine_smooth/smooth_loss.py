"""First-order smoothed Total Variation penalty on normalized perturbation residual, plus independent CPU FP64 audit."""
import numpy as np
import torch
from .settings import SmoothSettings

IMAGE_EPSILON = 8 / 255


def tv_terms(original, adversarial, settings: SmoothSettings):
    if not isinstance(settings, SmoothSettings):
        raise ValueError("SmoothSettings required")
    for name, value in (("original", original), ("adversarial", adversarial)):
        if (not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[0] < 1
                or value.shape[1] != 3 or min(value.shape[-2:]) < 2
                or value.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(value).all()
                or (value < 0).any() or (value > 1).any()):
            raise ValueError(name + " must be finite RGB [B,3,H>=2,W>=2] in [0,1]")
    if (original.shape != adversarial.shape or original.device != adversarial.device
            or original.dtype != adversarial.dtype):
        raise ValueError("original and adversarial must match shape/device/dtype")
    r = (adversarial - original.detach()) / IMAGE_EPSILON
    dx = r[:, :, :, 1:] - r[:, :, :, :-1]
    dy = r[:, :, 1:, :] - r[:, :, :-1, :]
    eps = settings.tv_eps
    tv_x = (dx.square() + eps * eps).sqrt().mean() - eps
    tv_y = (dy.square() + eps * eps).sqrt().mean() - eps
    tv_raw = 0.5 * (tv_x + tv_y)
    tv_weighted = settings.tv_weight * tv_raw
    return {"tv_raw": tv_raw, "tv_weighted": tv_weighted}


def _cpu_array(value, name):
    if hasattr(value, "device") and hasattr(value, "detach"):
        if value.device.type != "cpu":
            raise ValueError(name + " must already reside on CPU")
        value = value.detach().numpy()
    arr = np.asarray(value)
    if arr.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(name + " must have float32/float64 dtype")
    if arr.ndim != 4 or arr.shape[1] != 3 or min(arr.shape[-2:]) < 2 or arr.shape[0] < 1:
        raise ValueError(name + " must have nonempty B3HW (H,W>=2) shape")
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
        raise ValueError(name + " must be finite RGB in [0,1]")
    return arr.astype(np.float64, copy=True)


def recompute_tv_cpu(original_cpu, adversarial_cpu, settings: SmoothSettings):
    if not isinstance(settings, SmoothSettings):
        raise ValueError("SmoothSettings required")
    orig = _cpu_array(original_cpu, "original_cpu")
    adv = _cpu_array(adversarial_cpu, "adversarial_cpu")
    if orig.shape != adv.shape:
        raise ValueError("matching original/adversarial shapes required")
    diff = adv - orig
    r = diff / IMAGE_EPSILON
    dx = r[:, :, :, 1:] - r[:, :, :, :-1]
    dy = r[:, :, 1:, :] - r[:, :, :-1, :]
    eps = settings.tv_eps
    tv_x = float(np.sqrt(dx * dx + eps * eps).mean() - eps)
    tv_y = float(np.sqrt(dy * dy + eps * eps).mean() - eps)
    tv_raw = 0.5 * (tv_x + tv_y)
    tv_weighted = settings.tv_weight * tv_raw
    tv_l1_levels = 0.5 * (float(np.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1]).mean())
                          + float(np.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :]).mean())) * 255.0
    return {
        "tv_raw": tv_raw,
        "tv_weighted": tv_weighted,
        "mae_rgb_levels": float(np.abs(diff).mean() * 255.0),
        "tv_l1_levels": tv_l1_levels,
        "linf": float(np.abs(diff).max()),
    }

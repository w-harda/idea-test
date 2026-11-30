"""Normalized L2 Dirichlet gradient energy regularization and independent FP64 CPU recomputation."""
import numpy as np
import torch
from .settings import SmoothSettings

EPSILON_8_255 = 8.0 / 255.0


def grad_l2_terms(original, adversarial, settings: SmoothSettings):
    """Computes normalized 0.5 * mean(dx^2 + dy^2) on r = (adv - orig) / (8/255)."""
    r = (adversarial - original) / original.new_tensor(EPSILON_8_255)
    dx = r[:, :, :, 1:] - r[:, :, :, :-1]
    dy = r[:, :, 1:, :] - r[:, :, :-1, :]
    grad_l2_raw = 0.5 * (dx.square().mean() + dy.square().mean())
    grad_l2_weighted = original.new_tensor(settings.grad_l2_weight) * grad_l2_raw
    with torch.no_grad():
        diff_levels = (adversarial.detach() - original.detach()).abs() * 255.0
        tv_dx = (adversarial.detach()[:, :, :, 1:] - adversarial.detach()[:, :, :, :-1]
                 - (original.detach()[:, :, :, 1:] - original.detach()[:, :, :, :-1])).abs().mean() * 255.0
        tv_dy = (adversarial.detach()[:, :, 1:, :] - adversarial.detach()[:, :, :-1, :]
                 - (original.detach()[:, :, 1:, :] - original.detach()[:, :, :-1, :])).abs().mean() * 255.0
        tv_l1_levels = 0.5 * (tv_dx + tv_dy)
        mae_rgb_levels = diff_levels.mean()
    return {
        "grad_l2_raw": grad_l2_raw,
        "grad_l2_weighted": grad_l2_weighted,
        "tv_l1_levels": tv_l1_levels,
        "mae_rgb_levels": mae_rgb_levels,
    }


def recompute_grad_l2_cpu(original, adversarial, settings: SmoothSettings):
    """Independent NumPy/FP64 computation on CPU tensors for non-bypassable audit checks."""
    orig = original.detach().cpu().numpy().astype(np.float64)
    adv = adversarial.detach().cpu().numpy().astype(np.float64)
    diff = adv - orig
    r = diff / EPSILON_8_255
    dx = r[:, :, :, 1:] - r[:, :, :, :-1]
    dy = r[:, :, 1:, :] - r[:, :, :-1, :]
    grad_l2_raw = float(0.5 * (np.mean(dx * dx) + np.mean(dy * dy)))
    grad_l2_weighted = float(settings.grad_l2_weight * grad_l2_raw)
    tv_dx = float(np.mean(np.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1])) * 255.0)
    tv_dy = float(np.mean(np.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :])) * 255.0)
    return {
        "grad_l2_raw": grad_l2_raw,
        "grad_l2_weighted": grad_l2_weighted,
        "tv_l1_levels": float(0.5 * (tv_dx + tv_dy)),
        "mae_rgb_levels": float(np.mean(np.abs(diff)) * 255.0),
        "linf": float(np.max(np.abs(diff))),
    }

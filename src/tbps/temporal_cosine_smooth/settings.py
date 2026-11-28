"""Smooth G architecture, first-order TV smoothing, and sample-step gradient accumulation settings."""
from dataclasses import dataclass, asdict
import math
import numbers
from tbps.temporal_cosine.objectives import require


@dataclass(frozen=True)
class SmoothSettings:
    reflection_padding: bool = True
    spectral_norm: bool = True
    norm_mode: str = "channel_rms"
    antialias_downsample: bool = True
    tv_weight: float = 0.05
    tv_eps: float = 0.001
    accumulate_sample_steps: bool = True

    def __post_init__(self):
        for name in ("reflection_padding", "spectral_norm", "antialias_downsample", "accumulate_sample_steps"):
            require(type(getattr(self, name)) is bool, f"{name} must be bool")
        require(self.norm_mode in ("channel_rms", "instance"), "norm_mode must be channel_rms or instance")
        for name in ("tv_weight", "tv_eps"):
            val = getattr(self, name)
            require(not isinstance(val, bool) and isinstance(val, numbers.Real) and math.isfinite(val),
                    f"{name} must be finite real")
        require(self.tv_weight >= 0.0, "tv_weight must be nonnegative")
        require(self.tv_eps > 0.0, "tv_eps must be positive")

    def record(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, mapping):
        require(isinstance(mapping, dict), "smooth_control mapping required")
        allowed = {
            "reflection_padding", "spectral_norm", "norm_mode",
            "antialias_downsample", "tv_weight", "tv_eps", "accumulate_sample_steps",
        }
        unknown = set(mapping) - allowed
        require(not unknown, f"unknown smooth_control keys: {sorted(unknown)}")
        return cls(**mapping)

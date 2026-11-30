"""Explicit independent switches for SmoothImageGeneratorV2 and L2 gradient regularization."""
from dataclasses import asdict, dataclass
import math
from tbps.artifacts import ArtifactError


def _require(ok, message):
    if not ok:
        raise ArtifactError(message)


@dataclass(frozen=True)
class SmoothSettings:
    reflection_padding: bool = True
    norm_mode: str = "channel_rms"
    antialias_downsample: bool = True
    spectral_norm: bool = False
    output_blur_kernel: int = 7
    output_blur_sigma: float = 1.5
    grad_l2_weight: float = 0.02

    def __post_init__(self):
        for name in ("reflection_padding", "antialias_downsample", "spectral_norm"):
            _require(type(getattr(self, name)) is bool, name + " must be bool")
        _require(self.norm_mode in ("channel_rms", "instance"), "invalid norm_mode")
        _require(type(self.output_blur_kernel) is int
                 and (self.output_blur_kernel == 0 or (self.output_blur_kernel >= 3 and self.output_blur_kernel % 2 == 1)),
                 "output_blur_kernel must be 0 or an odd int >= 3")
        _require(type(self.output_blur_sigma) in (int, float) and math.isfinite(self.output_blur_sigma)
                 and self.output_blur_sigma > 0.0, "positive finite output_blur_sigma required")
        _require(type(self.grad_l2_weight) in (int, float) and math.isfinite(self.grad_l2_weight)
                 and self.grad_l2_weight >= 0.0, "nonnegative finite grad_l2_weight required")

    def record(self):
        d = asdict(self)
        d["output_blur_sigma"] = float(d["output_blur_sigma"])
        d["grad_l2_weight"] = float(d["grad_l2_weight"])
        return d

    @classmethod
    def from_dict(cls, data):
        _require(isinstance(data, dict), "smooth_control mapping required")
        fields = {k for k in cls.__dataclass_fields__}
        _require(set(data) == fields, "exact smooth_control configuration keys required")
        return cls(**data)

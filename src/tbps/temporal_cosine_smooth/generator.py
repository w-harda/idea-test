"""Smooth image-only generator without spatial mean-subtraction or forward hooks/buffer drift."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import math
import numbers

DEFAULT_EPSILON = 8 / 255


def checked_epsilon(epsilon):
    if (isinstance(epsilon, bool) or not isinstance(epsilon, numbers.Real)
            or not math.isfinite(epsilon) or not 0 <= epsilon <= DEFAULT_EPSILON):
        raise ValueError("epsilon must be finite and within [0, 8/255]")
    return float(epsilon)


def check_pixels(image, name="image"):
    if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] < 1
            or image.shape[1] != 3 or min(image.shape[2:]) < 1
            or image.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(image).all() or (image < 0).any() or (image > 1).any()):
        raise ValueError(name + " must be finite float32/float64 RGB [B,3,H,W] in [0,1]")


def epsilon_tensor(reference, epsilon=DEFAULT_EPSILON):
    epsilon = checked_epsilon(epsilon)
    cap = reference.new_tensor(epsilon)
    with torch.no_grad():
        if float(cap.double()) > epsilon:
            cap = torch.nextafter(cap, torch.zeros_like(cap))
    return cap
from .settings import SmoothSettings


class ChannelSpatialRMSNorm2d(nn.Module):
    """Scale by joint (C, H, W) RMS without subtracting spatial mean mu_{H,W}."""

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.channels))
        self.bias = nn.Parameter(torch.zeros(self.channels))

    def forward(self, x):
        rms = (x.square().mean(dim=(1, 2, 3), keepdim=True) + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * (x / rms) + self.bias.view(1, -1, 1, 1)


class SpectralCappedConv2d(nn.Module):
    """Conv2d with optional reflection padding and pure functional spectral cap (no mutable buffers/hooks)."""

    def __init__(self, in_c: int, out_c: int, kernel: int, stride: int = 1,
                 capped: bool = True, reflect: bool = True, bias: bool = True):
        super().__init__()
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.kernel = int(kernel)
        self.stride = int(stride)
        self.pad = self.kernel // 2
        self.capped = bool(capped)
        self.reflect = bool(reflect)
        conv = nn.Conv2d(self.in_c, self.out_c, self.kernel, stride=self.stride, padding=0, bias=bias)
        self.weight = conv.weight
        self.bias = conv.bias
        with torch.random.fork_rng(devices=[]):
            u0 = F.normalize(torch.randn(self.out_c), dim=0, eps=1e-12)
        self.register_buffer("u0", u0)

    def spectral_weight(self):
        if not self.capped:
            return self.weight
        w_mat = self.weight.flatten(1)
        u = self.u0.to(dtype=w_mat.dtype, device=w_mat.device)
        for _ in range(12):
            v = F.normalize(w_mat.t() @ u, dim=0, eps=1e-12)
            u = F.normalize(w_mat @ v, dim=0, eps=1e-12)
        sigma = torch.linalg.vector_norm(w_mat @ v)
        return self.weight / sigma.clamp_min(1.0)

    def forward(self, x):
        if self.pad > 0:
            if self.reflect:
                h, w = x.shape[-2:]
                if h > self.pad and w > self.pad:
                    x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
                else:
                    x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
            else:
                x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="constant", value=0.0)
        return F.conv2d(x, self.spectral_weight(), self.bias, stride=self.stride, padding=0)


class BlurDownsample2d(nn.Module):
    """Fixed [1,2,1]x[1,2,1]/16 binomial low-pass depthwise stride-2 downsample."""

    def __init__(self, channels: int, reflect: bool = True):
        super().__init__()
        self.channels = int(channels)
        self.reflect = bool(reflect)
        vec = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (vec[:, None] * vec[None, :]) / 16.0
        self.register_buffer("kernel", k2d.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))

    def forward(self, x):
        if self.reflect:
            h, w = x.shape[-2:]
            mode = "reflect" if (h > 1 and w > 1) else "replicate"
            x = F.pad(x, (1, 1, 1, 1), mode=mode)
        else:
            x = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
        return F.conv2d(x, self.kernel.to(dtype=x.dtype, device=x.device), stride=2, groups=self.channels)


def _make_norm(channels: int, mode: str):
    if mode == "channel_rms":
        return ChannelSpatialRMSNorm2d(channels)
    return nn.InstanceNorm2d(channels, affine=True, track_running_stats=False)


class SmoothResidualBlock(nn.Module):
    def __init__(self, channels: int, settings: SmoothSettings):
        super().__init__()
        self.body = nn.Sequential(
            SpectralCappedConv2d(channels, channels, 3, stride=1,
                                 capped=settings.spectral_norm, reflect=settings.reflection_padding),
            _make_norm(channels, settings.norm_mode),
            nn.SiLU(),
            SpectralCappedConv2d(channels, channels, 3, stride=1,
                                 capped=settings.spectral_norm, reflect=settings.reflection_padding),
            _make_norm(channels, settings.norm_mode),
        )

    def forward(self, x):
        return x + self.body(x)


class SmoothImageGenerator(nn.Module):
    """Image-only generator with reflection padding, spectral cap, RMS norm, and anti-aliased downsample."""

    def __init__(self, width=32, blocks=4, epsilon=DEFAULT_EPSILON, settings=None):
        super().__init__()
        if type(width) is not int or width < 1 or type(blocks) is not int or blocks < 1:
            raise ValueError("positive integer width/blocks required")
        if settings is None:
            settings = SmoothSettings()
        if not isinstance(settings, SmoothSettings):
            raise ValueError("SmoothSettings required")
        self.width, self.blocks = width, blocks
        self.epsilon = checked_epsilon(epsilon)
        self.settings = settings
        sn = settings.spectral_norm
        rf = settings.reflection_padding
        nm = settings.norm_mode

        self.encoder = nn.Sequential(
            SpectralCappedConv2d(3, width, 7, stride=1, capped=sn, reflect=rf),
            _make_norm(width, nm),
            nn.SiLU(),
        )
        self.down1 = self._make_down(width, 2 * width, settings)
        self.down2 = self._make_down(2 * width, 4 * width, settings)
        self.residual = nn.Sequential(*(SmoothResidualBlock(4 * width, settings) for _ in range(blocks)))
        self.up1 = nn.Sequential(
            SpectralCappedConv2d(4 * width, 2 * width, 3, stride=1, capped=sn, reflect=rf),
            _make_norm(2 * width, nm),
            nn.SiLU(),
        )
        self.up2 = nn.Sequential(
            SpectralCappedConv2d(2 * width, width, 3, stride=1, capped=sn, reflect=rf),
            _make_norm(width, nm),
            nn.SiLU(),
        )
        self.output = SpectralCappedConv2d(width, 3, 7, stride=1, capped=False, reflect=rf)

    @staticmethod
    def _make_down(in_c, out_c, settings: SmoothSettings):
        sn, rf, nm = settings.spectral_norm, settings.reflection_padding, settings.norm_mode
        if settings.antialias_downsample:
            return nn.Sequential(
                SpectralCappedConv2d(in_c, out_c, 3, stride=1, capped=sn, reflect=rf),
                _make_norm(out_c, nm),
                nn.SiLU(),
                BlurDownsample2d(out_c, reflect=rf),
            )
        return nn.Sequential(
            SpectralCappedConv2d(in_c, out_c, 3, stride=2, capped=sn, reflect=rf),
            _make_norm(out_c, nm),
            nn.SiLU(),
        )

    def forward(self, image):
        check_pixels(image)
        if min(image.shape[2:]) < 8:
            raise ValueError("generator spatial dimensions must be at least 8")
        h0 = self.encoder(2 * image - 1)
        h1 = self.down1(h0)
        hidden = self.residual(self.down2(h1))
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[-2:], mode="bilinear", align_corners=False))
        hidden = self.up2(F.interpolate(hidden, size=image.shape[-2:], mode="bilinear", align_corners=False))
        return epsilon_tensor(image, self.epsilon) * torch.tanh(self.output(hidden))


def build_generator(base_generator, settings: SmoothSettings):
    if not isinstance(settings, SmoothSettings):
        raise ValueError("SmoothSettings required")
    if (not settings.reflection_padding and not settings.spectral_norm
            and settings.norm_mode == "instance" and not settings.antialias_downsample):
        return copy.deepcopy(base_generator)
    return SmoothImageGenerator(
        width=base_generator.width,
        blocks=base_generator.blocks,
        epsilon=base_generator.epsilon,
        settings=settings,
    )

"""SmoothImageGeneratorV2: reflection pad, RMS norm, antialias downsample, and Gaussian output blur."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .settings import SmoothSettings

DEFAULT_EPSILON = 8 / 255


def checked_epsilon(epsilon):
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or not 0 < epsilon <= 1:
        raise ValueError("epsilon must be finite in (0, 1]")
    return float(epsilon)


def check_pixels(image):
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("RGB tensor of shape [N, 3, H, W] required")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("finite floating pixels required")
    if float(image.detach().min()) < 0.0 or float(image.detach().max()) > 1.0:
        raise ValueError("pixels must stay in [0, 1]")


def epsilon_tensor(image, epsilon):
    cap = image.new_tensor(epsilon)
    with torch.no_grad():
        if float(cap.double()) > epsilon:
            cap = torch.nextafter(cap, torch.zeros_like(cap))
    return cap


class ChannelSpatialRMSNorm2d(nn.Module):
    """Joint (C, H, W) RMS norm preserving DC offset without spatial mean subtraction."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, self.channels, 1, 1))

    def forward(self, x):
        rms = torch.sqrt(x.square().mean(dim=(1, 2, 3), keepdim=True) + self.eps)
        return x / rms * self.weight + self.bias


class BlurDownsample2d(nn.Module):
    """Separable 3x3 binomial [1,2,1]/4 x [1,2,1]/4 anti-aliased stride-2 downsampler."""

    def __init__(self, channels):
        super().__init__()
        self.channels = int(channels)
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 16.0
        self.register_buffer("kernel", k.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))

    def forward(self, x):
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, self.kernel, stride=2, padding=0, groups=self.channels)


class GaussianOutputBlur2d(nn.Module):
    """Fixed separable normalized 1D Gaussian filter applied after tanh; preserves |raw| < 1 by convexity."""

    def __init__(self, kernel_size=7, sigma=1.5):
        super().__init__()
        if type(kernel_size) is not int or kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("odd integer kernel_size >= 3 required")
        if sigma <= 0:
            raise ValueError("positive sigma required")
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.sigma = float(sigma)
        coords = torch.arange(kernel_size, dtype=torch.float32) - self.pad
        k = torch.exp(-0.5 * (coords / self.sigma).square())
        k = k / k.sum()
        self.register_buffer("kernel_1d", k.clone())

    def forward(self, x):
        c = x.shape[1]
        kx = self.kernel_1d.to(dtype=x.dtype, device=x.device).view(1, 1, 1, self.kernel_size).expand(c, 1, 1, self.kernel_size)
        ky = self.kernel_1d.to(dtype=x.dtype, device=x.device).view(1, 1, self.kernel_size, 1).expand(c, 1, self.kernel_size, 1)
        x = F.pad(x, (self.pad, self.pad, 0, 0), mode="reflect")
        x = F.conv2d(x, kx, groups=c)
        x = F.pad(x, (0, 0, self.pad, self.pad), mode="reflect")
        return F.conv2d(x, ky, groups=c)


class SpectralCappedConv2d(nn.Module):
    """Hookless functional spectral norm cap ||W||_2 <= 1 with fixed power iteration seed."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, power_iterations=12):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.power_iterations = int(power_iterations)
        conv = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding)
        self.weight = conv.weight
        self.bias = conv.bias
        u0 = torch.ones(self.out_channels, dtype=torch.float32)
        u0 = u0 / u0.norm()
        self.register_buffer("u0", u0)

    def _effective_weight(self):
        w_mat = self.weight.reshape(self.out_channels, -1)
        u = self.u0.to(dtype=w_mat.dtype, device=w_mat.device)
        with torch.no_grad():
            for _ in range(self.power_iterations):
                v = F.normalize(torch.mv(w_mat.t(), u), dim=0, eps=1e-12)
                u = F.normalize(torch.mv(w_mat, v), dim=0, eps=1e-12)
        sigma = torch.dot(u, torch.mv(w_mat, v)).clamp_min(1e-12)
        return self.weight / sigma.clamp_min(1.0)

    def forward(self, x):
        return F.conv2d(x, self._effective_weight(), self.bias, stride=self.stride, padding=self.padding)


def _make_conv(in_c, out_c, kernel=3, stride=1, *, reflection_padding=True, spectral_norm=False):
    pad = kernel // 2
    layers = []
    conv_pad = pad
    if reflection_padding and pad > 0:
        layers.append(nn.ReflectionPad2d(pad))
        conv_pad = 0
    if spectral_norm:
        layers.append(SpectralCappedConv2d(in_c, out_c, kernel, stride=stride, padding=conv_pad))
    else:
        layers.append(nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=conv_pad))
    return layers


def _make_norm(channels, norm_mode):
    if norm_mode == "channel_rms":
        return ChannelSpatialRMSNorm2d(channels)
    return nn.InstanceNorm2d(channels, affine=True, track_running_stats=False)


def _conv_block(in_c, out_c, kernel=3, stride=1, *, settings: SmoothSettings):
    layers = []
    if stride > 1 and settings.antialias_downsample:
        layers.extend(_make_conv(in_c, out_c, kernel=kernel, stride=1,
                                 reflection_padding=settings.reflection_padding,
                                 spectral_norm=settings.spectral_norm))
        layers.append(_make_norm(out_c, settings.norm_mode))
        layers.append(nn.SiLU())
        layers.append(BlurDownsample2d(out_c))
        return nn.Sequential(*layers)
    layers.extend(_make_conv(in_c, out_c, kernel=kernel, stride=stride,
                             reflection_padding=settings.reflection_padding,
                             spectral_norm=settings.spectral_norm))
    layers.append(_make_norm(out_c, settings.norm_mode))
    layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class SmoothResidualBlock(nn.Module):
    def __init__(self, channels, settings: SmoothSettings):
        super().__init__()
        layers = [
            _conv_block(channels, channels, settings=settings),
            *_make_conv(channels, channels, kernel=3, stride=1,
                        reflection_padding=settings.reflection_padding,
                        spectral_norm=settings.spectral_norm),
            _make_norm(channels, settings.norm_mode),
        ]
        self.body = nn.Sequential(*layers)

    def forward(self, image):
        return image + self.body(image)


class SmoothImageGeneratorV2(nn.Module):
    def __init__(self, width=32, blocks=4, epsilon=DEFAULT_EPSILON, settings: SmoothSettings = None):
        super().__init__()
        if type(width) is not int or width < 1 or type(blocks) is not int or blocks < 1:
            raise ValueError("positive integer width/blocks required")
        self.width = width
        self.blocks = blocks
        self.epsilon = checked_epsilon(epsilon)
        self.settings = settings or SmoothSettings()
        self.encoder = _conv_block(3, width, kernel=7, settings=self.settings)
        self.down1 = _conv_block(width, 2 * width, stride=2, settings=self.settings)
        self.down2 = _conv_block(2 * width, 4 * width, stride=2, settings=self.settings)
        self.residual = nn.Sequential(*(SmoothResidualBlock(4 * width, self.settings) for _ in range(blocks)))
        self.up1 = _conv_block(4 * width, 2 * width, settings=self.settings)
        self.up2 = _conv_block(2 * width, width, settings=self.settings)
        out_layers = _make_conv(width, 3, kernel=7, stride=1,
                                reflection_padding=self.settings.reflection_padding,
                                spectral_norm=False)
        self.output = out_layers[0] if len(out_layers) == 1 else nn.Sequential(*out_layers)
        if self.settings.output_blur_kernel > 0:
            self.output_blur = GaussianOutputBlur2d(
                kernel_size=self.settings.output_blur_kernel,
                sigma=self.settings.output_blur_sigma,
            )
        else:
            self.output_blur = None

    def forward(self, image):
        check_pixels(image)
        if min(image.shape[2:]) < 8:
            raise ValueError("generator spatial dimensions must be at least 8")
        h0 = self.encoder(2 * image - 1)
        h1 = self.down1(h0)
        hidden = self.residual(self.down2(h1))
        hidden = self.up1(F.interpolate(hidden, size=h1.shape[-2:], mode="bilinear", align_corners=False))
        hidden = self.up2(F.interpolate(hidden, size=image.shape[-2:], mode="bilinear", align_corners=False))
        raw = torch.tanh(self.output(hidden))
        if self.output_blur is not None:
            raw = self.output_blur(raw).clamp(-1.0, 1.0)
        return epsilon_tensor(image, self.epsilon) * raw


def build_generator(base_generator, settings: SmoothSettings):
    return SmoothImageGeneratorV2(
        width=int(base_generator.width),
        blocks=int(base_generator.blocks),
        epsilon=float(base_generator.epsilon),
        settings=settings,
    )

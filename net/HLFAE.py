"""High-low frequency adaptive enhancement modules."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GaussianBlur(nn.Module):
    """Gaussian blur for low-frequency extraction."""
    def __init__(self, channels, kernel_size=5, sigma=1.5):
        super(GaussianBlur, self).__init__()
        self.channels = channels
        
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gauss_1d = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss_1d = gauss_1d / gauss_1d.sum()
        gauss_2d = gauss_1d.unsqueeze(1) @ gauss_1d.unsqueeze(0)
        
        kernel = gauss_2d.expand(channels, 1, kernel_size, kernel_size).contiguous()
        self.register_buffer('kernel', kernel)
        self.padding = kernel_size // 2
        
    def forward(self, x):
        return F.conv2d(x, self.kernel, padding=self.padding, groups=self.channels)


class EfficientChannelAttention(nn.Module):
    """Efficient channel attention."""
    def __init__(self, channels, gamma=2, b=1):
        super(EfficientChannelAttention, self).__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SpatialAttention(nn.Module):
    """Spatial attention."""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class HighFrequencyEnhance(nn.Module):
    """High-frequency enhancement branch."""
    def __init__(self, channels, use_edge_prior: bool = True, use_adaptive_gate: bool = True):
        super(HighFrequencyEnhance, self).__init__()
        self.use_edge_prior = use_edge_prior
        self.use_adaptive_gate = use_adaptive_gate
        
        self.edge_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)
        self.edge_conv.weight.data = laplacian.unsqueeze(0).unsqueeze(0).expand(channels, 1, 3, 3).contiguous() / 4.0
        
        self.enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, high_freq):
        if self.use_edge_prior:
            edge = self.edge_conv(high_freq)
            enhance_input = high_freq + edge
        else:
            enhance_input = high_freq
        
        enhanced = self.enhance(enhance_input)
        
        if self.use_adaptive_gate:
            return high_freq + self.gate(enhanced) * enhanced
        return high_freq + enhanced


class LowFrequencyEnhance(nn.Module):
    """Low-frequency enhancement branch."""
    def __init__(self, channels):
        super(LowFrequencyEnhance, self).__init__()
        
        self.context = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        
        reduced = max(channels // 4, 1)
        self.global_feat = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(reduced, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, low_freq):
        context = self.context(low_freq)
        return low_freq + context * self.global_feat(context)


class HLFAE(nn.Module):
    """High-low frequency adaptive enhancement module."""
    def __init__(self, channels, use_edge_prior: bool = True, use_adaptive_gate: bool = True):
        super(HLFAE, self).__init__()
        
        self.gaussian_blur = GaussianBlur(channels)
        self.high_enhance = HighFrequencyEnhance(
            channels,
            use_edge_prior=use_edge_prior,
            use_adaptive_gate=use_adaptive_gate
        )
        self.low_enhance = LowFrequencyEnhance(channels)
        self.channel_attn = EfficientChannelAttention(channels)
        self.spatial_attn = SpatialAttention(kernel_size=5)
        
        self.alpha = nn.Parameter(torch.tensor(0.3))
        self.beta = nn.Parameter(torch.tensor(0.3))
        self.scale = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x):
        identity = x
        
        low_freq = self.gaussian_blur(x)
        high_freq = x - low_freq
        
        high_enhanced = self.high_enhance(high_freq)
        low_enhanced = self.low_enhance(low_freq)
        
        fused = x + self.alpha * high_enhanced + self.beta * low_enhanced
        fused = self.channel_attn(fused)
        fused = self.spatial_attn(fused)
        
        return identity + self.scale * (fused - identity)


class HLFAE_Lite(nn.Module):
    """Lightweight decoder variant."""
    def __init__(self, channels):
        super(HLFAE_Lite, self).__init__()
        
        self.blur = nn.AvgPool2d(3, stride=1, padding=1)
        
        self.high_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        
        self.low_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        
        self.fusion = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.attn = EfficientChannelAttention(channels)
        self.scale = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x):
        identity = x
        
        low = self.blur(x)
        high = x - low
        
        fused = self.fusion(torch.cat([self.high_conv(high), self.low_conv(low)], dim=1))
        fused = self.attn(fused)
        
        return identity + self.scale * fused

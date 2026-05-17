"""Fast Fourier Convolution (FFC) 模块。

LaMa 的核心组件。FFC 在局部分支（标准卷积）和全局分支（频域卷积）
之间拆分特征图，使模型能捕获全局上下文。

参考: Suvorov et al., "Resolution-robust Large Mask Inpainting with
Fourier Convolutions", WACV 2022.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierUnit(nn.Module):
    """频域卷积单元。在频域中对特征图做卷积。"""

    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        self.groups = groups

        # 频域卷积权重（复数，实部和虚部分别学习）
        self.conv_weight = nn.Parameter(
            torch.randn(out_channels, in_channels // groups, 2)
        )
        nn.init.kaiming_normal_(self.conv_weight, mode='fan_out')

    def forward(self, x):
        """在频域中处理。

        Args:
            x: (B, C, H, W) 空间域特征图

        Returns:
            (B, C_out, H, W) 频域处理后的特征图
        """
        B, C, H, W = x.shape

        # RFFT (实数 FFT) -> (B, C, H, W//2+1) 复数
        x_fft = torch.fft.rfft2(x, norm='ortho')

        # 频域卷积：分组逐元素复乘
        x_fft = x_fft.reshape(B, self.groups, C // self.groups, H, W // 2 + 1)
        weight = torch.view_as_complex(self.conv_weight)  # [out_C, in_C_per_group]
        out_per_group = weight.shape[0] // self.groups
        weight = weight.view(self.groups, out_per_group, weight.shape[1])  # [groups, k, c]
        # x_fft: [B, groups, c, H, W_freq], weight: [groups, k, c]
        # contract over c: sum_c x[b,g,c,h,w] * w[g,k,c] -> [B, groups, k, H, W_freq]
        x_fft = torch.einsum('bgchw,gkc->bgkhw', x_fft, weight.to(x_fft.dtype))

        x_fft = x_fft.reshape(B, -1, H, W // 2 + 1)

        # 逆 FFT 回到空间域
        x = torch.fft.irfft2(x_fft, s=(H, W), norm='ortho')

        return x


class SpectralTransform(nn.Module):
    """频谱变换：空间域 -> FFT -> 频域卷积 -> 逆FFT -> 空间域。"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride

        if stride == 2:
            # 下采样：用 stride-2 卷积替代
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.downsample = nn.Identity()

        self.fourier_unit = FourierUnit(in_channels, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.stride == 2:
            x = self.downsample(x)

        x_freq = self.fourier_unit(x)
        x = self.conv1(x + x_freq)
        x = self.bn(x)
        x = self.relu(x)

        return x


class FFCBlock(nn.Module):
    """FFC 模块：同时处理局部（空间域）和全局（频域）信息。

    将输入特征分为两部分：
    - out_l: 局部输出（空间域卷积）
    - out_g: 全局输出（FFT -> 频域卷积 -> iFFT）

    信息在局部和全局分支之间交叉流动。
    """

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 ratio_g_in=0.5, ratio_g_out=0.5):
        super().__init__()
        self.ratio_g_in = ratio_g_in
        self.ratio_g_out = ratio_g_out

        in_l = int(in_channels * (1 - ratio_g_in))
        in_g = int(in_channels * ratio_g_in)
        out_l = int(out_channels * (1 - ratio_g_out))
        out_g = int(out_channels * ratio_g_out)

        # 局部卷积分支
        self.conv_l2l = nn.Conv2d(in_l, out_l, kernel_size, padding=kernel_size // 2) if in_l > 0 and out_l > 0 else nn.Identity()
        self.conv_l2g = nn.Conv2d(in_l, out_g, kernel_size, padding=kernel_size // 2) if in_l > 0 and out_g > 0 else nn.Identity()
        self.conv_g2l = nn.Conv2d(in_g, out_l, kernel_size, padding=kernel_size // 2) if in_g > 0 and out_l > 0 else nn.Identity()
        self.conv_g2g = SpectralTransform(in_g, out_g) if in_g > 0 and out_g > 0 else nn.Identity()

        self.bn_l = nn.BatchNorm2d(out_l) if out_l > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(out_g) if out_g > 0 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 拆分为局部和全局部分
        in_l = int(x.shape[1] * (1 - self.ratio_g_in))
        x_l = x[:, :in_l] if in_l > 0 else None
        x_g = x[:, in_l:] if in_l < x.shape[1] else None

        out_l_parts, out_g_parts = [], []

        if x_l is not None:
            out_l_parts.append(self.conv_l2l(x_l))
            out_g_parts.append(self.conv_l2g(x_l))
        if x_g is not None:
            out_l_parts.append(self.conv_g2l(x_g))
            out_g_parts.append(self.conv_g2g(x_g))

        out_l = sum(out_l_parts) if out_l_parts else None
        out_g = sum(out_g_parts) if out_g_parts else None

        if out_l is not None:
            out_l = self.relu(self.bn_l(out_l))
        if out_g is not None:
            out_g = self.relu(self.bn_g(out_g))

        # 拼接局部和全局输出
        parts = [p for p in [out_l, out_g] if p is not None]
        if len(parts) > 1:
            return torch.cat(parts, dim=1)
        return parts[0]


class FFCResNetBlock(nn.Module):
    """带 FFC 的残差模块。"""

    def __init__(self, channels, ratio_g=0.5):
        super().__init__()
        self.ffc1 = FFCBlock(channels, channels, ratio_g_in=ratio_g, ratio_g_out=ratio_g)
        self.ffc2 = FFCBlock(channels, channels, ratio_g_in=ratio_g, ratio_g_out=ratio_g)

    def forward(self, x):
        identity = x
        out = self.ffc1(x)
        out = self.ffc2(out)
        return out + identity

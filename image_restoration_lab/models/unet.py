"""U-Net with Partial Convolution for image inpainting.

基于论文: Liu et al., "Image Inpainting for Irregular Holes Using Partial Convolutions", ECCV 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialConv2d(nn.Module):
    """部分卷积层：仅对有效像素做卷积，并用 mask 传播机制处理缺失区域。

    核心逻辑：
    1. 对输入做卷积，同时用相同的卷积核对 mask 做卷积（所有权重为 1）
    2. 用 mask_conv 结果归一化输出
    3. 更新 mask：如果至少有一个有效像素参与了该位置的卷积，则该位置变为有效
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, bias=True):
        super().__init__()
        self.stride = stride
        self.padding = kernel_size // 2
        self.kernel_size = kernel_size

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels,
                                                kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

        # 更新 mask 的卷积（固定权重为 1，不可训练）
        self.mask_update_weight = torch.ones(1, 1, kernel_size, kernel_size)
        self.slide_winsize = kernel_size ** 2

    def forward(self, x, mask):
        """前向传播。

        Args:
            x: (B, C, H, W) 输入特征图
            mask: (B, 1, H, W) 二值 mask, 1=有效, 0=缺失

        Returns:
            out: (B, C_out, H_out, W_out) 输出特征图
            updated_mask: (B, 1, H_out, W_out) 更新后的 mask
        """
        # 对输入做标准卷积
        x_masked = x * mask
        out = F.conv2d(x_masked, self.weight, self.bias,
                       stride=self.stride, padding=self.padding)

        # 对 mask 做卷积（使用固定全 1 卷积核）
        with torch.no_grad():
            mask_out = F.conv2d(
                mask, self.mask_update_weight.to(mask.device),
                stride=self.stride, padding=self.padding
            )

        # 缩放因子：mask_out / slide_winsize 表示该位置有效像素占比
        # clamp 防止全-hole窗口时 scale 溢出（mask_out=0 → scale=9e8）
        eps = 1e-6
        scale = self.slide_winsize / (mask_out + eps)
        scale = torch.clamp(scale, max=self.slide_winsize)
        out = out * scale

        # 更新 mask：如果有任何有效输入，输出位置变为有效
        updated_mask = torch.clamp(mask_out, 0, 1)

        return out, updated_mask


class EncoderBlock(nn.Module):
    """U-Net 编码器块：PartialConv -> BN -> ReLU -> PartialConv -> BN -> ReLU -> MaxPool"""

    def __init__(self, in_ch, out_ch, use_bn=True):
        super().__init__()
        self.pconv1 = PartialConv2d(in_ch, out_ch)
        self.bn1 = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.pconv2 = PartialConv2d(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x, mask):
        x, mask = self.pconv1(x, mask)
        x = F.relu(self.bn1(x))
        x, mask = self.pconv2(x, mask)
        x_before_pool = F.relu(self.bn2(x))

        # 对于 max pool，需要调整 mask
        x_pooled = self.pool(x_before_pool)
        mask_pooled = F.max_pool2d(mask, 2, 2)

        return x_pooled, mask_pooled, x_before_pool, mask


class DecoderBlock(nn.Module):
    """U-Net 解码器块：Upsample -> Concat(skip) -> PartialConv -> BN -> ReLU -> PartialConv -> BN -> ReLU"""

    def __init__(self, in_ch, skip_ch, out_ch, use_bn=True):
        super().__init__()
        # 上采样
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.pconv1 = PartialConv2d(in_ch + skip_ch, out_ch)
        self.bn1 = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.pconv2 = PartialConv2d(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()

    def forward(self, x, mask, skip_x, skip_mask):
        x = self.up(x)
        mask = self.up(mask)

        # 确保尺寸匹配
        if x.shape[2:] != skip_x.shape[2:]:
            x = F.interpolate(x, size=skip_x.shape[2:], mode='bilinear', align_corners=False)
            mask = F.interpolate(mask, size=skip_x.shape[2:], mode='nearest')

        # 拼接跳跃连接
        x = torch.cat([x, skip_x], dim=1)
        mask = mask * skip_mask

        x, mask = self.pconv1(x, mask)
        x = F.relu(self.bn1(x))
        x, mask = self.pconv2(x, mask)
        x = F.relu(self.bn2(x))

        return x, mask


class PartialConvUNet(nn.Module):
    """U-Net with Partial Convolution for Image Inpainting.

    Args:
        in_channels: 输入通道数 (RGB + mask = 4)
        out_channels: 输出通道数 (RGB = 3)
        base_ch: 基础通道数
    """

    def __init__(self, in_channels=4, out_channels=3, base_ch=64):
        super().__init__()

        # 编码器
        self.enc1 = EncoderBlock(in_channels, base_ch)
        self.enc2 = EncoderBlock(base_ch, base_ch * 2)
        self.enc3 = EncoderBlock(base_ch * 2, base_ch * 4)
        self.enc4 = EncoderBlock(base_ch * 4, base_ch * 8)
        self.enc5 = EncoderBlock(base_ch * 8, base_ch * 8)

        # 瓶颈层
        self.bottleneck_conv1 = PartialConv2d(base_ch * 8, base_ch * 16)
        self.bottleneck_bn1 = nn.BatchNorm2d(base_ch * 16)
        self.bottleneck_conv2 = PartialConv2d(base_ch * 16, base_ch * 16)
        self.bottleneck_bn2 = nn.BatchNorm2d(base_ch * 16)

        # 解码器
        self.dec5 = DecoderBlock(base_ch * 16, base_ch * 8, base_ch * 8)
        self.dec4 = DecoderBlock(base_ch * 8, base_ch * 8, base_ch * 4)
        self.dec3 = DecoderBlock(base_ch * 4, base_ch * 4, base_ch * 2)
        self.dec2 = DecoderBlock(base_ch * 2, base_ch * 2, base_ch)
        self.dec1 = DecoderBlock(base_ch, in_channels, base_ch // 2)

        # 输出层
        self.output_conv = nn.Conv2d(base_ch // 2 + in_channels, out_channels, 3, padding=1)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, PartialConv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, mask):
        """前向传播。

        Args:
            x: (B, 3, H, W) damaged image
            mask: (B, 1, H, W) binary mask, 1=valid, 0=missing

        Returns:
            output: (B, 3, H, W) inpainted image
        """
        # 拼接 image 和 mask 作为输入
        inp = torch.cat([x, mask], dim=1)
        m = mask

        # 编码器路径
        e1, m1, s1, sm1 = self.enc1(inp, m)
        e2, m2, s2, sm2 = self.enc2(e1, m1)
        e3, m3, s3, sm3 = self.enc3(e2, m2)
        e4, m4, s4, sm4 = self.enc4(e3, m3)
        e5, m5, s5, sm5 = self.enc5(e4, m4)

        # 瓶颈层
        b, bm = self.bottleneck_conv1(s5, sm5)
        b = F.relu(self.bottleneck_bn1(b))
        b, bm = self.bottleneck_conv2(b, bm)
        b = F.relu(self.bottleneck_bn2(b))

        # 解码器路径
        d5, dm5 = self.dec5(b, bm, s5, sm5)
        d4, dm4 = self.dec4(d5, dm5, s4, sm4)
        d3, dm3 = self.dec3(d4, dm4, s3, sm3)
        d2, dm2 = self.dec2(d3, dm3, s2, sm2)
        d1, dm1 = self.dec1(d2, dm2, inp, m)

        # 输出层
        raw = self.output_conv(torch.cat([d1, inp], dim=1))
        raw = torch.sigmoid(raw)

        # mask-based blending: 有效区域保留原图，hole 区域用模型预测
        out = raw * (1.0 - mask) + x * mask

        return out

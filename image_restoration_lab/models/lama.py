"""LaMa (Large Mask Inpainting) 模型。

简化版实现，包含 FFC 模块和 Mask-aware 卷积。
参考: Suvorov et al., WACV 2022.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffc import FFCResNetBlock


class LaMaInpainting(nn.Module):
    """LaMa 图像修复模型。

    架构：
    - 输入: damaged RGB + mask (4 通道)
    - 浅层特征提取 (标准卷积)
    - FFC ResNet 瓶颈层（大感受野）
    - 上采样 + 跳跃连接到输出
    """

    def __init__(self, in_channels=4, out_channels=3, base_ch=64,
                 num_ffc_blocks=9, ratio_g=0.5):
        super().__init__()

        # 初始特征提取
        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 7, padding=3, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )

        # 下采样
        self.down1 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),
        )

        # FFC 残差瓶颈
        ffc_channels = base_ch * 4
        self.ffc_blocks = nn.Sequential(*[
            FFCResNetBlock(ffc_channels, ratio_g=ratio_g)
            for _ in range(num_ffc_blocks)
        ])

        # 上采样 + 输出
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )

        self.conv_out = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x, mask):
        """前向传播。

        Args:
            x: (B, 3, H, W) damaged image, values in [0, 1]
            mask: (B, 1, H, W) binary mask, 1=valid, 0=missing (hole)

        Returns:
            (B, 3, H, W) inpainted image
        """
        inp = torch.cat([x, mask], dim=1)

        # 特征提取
        f0 = self.conv_in(inp)
        f1 = self.down1(f0)
        f2 = self.down2(f1)

        # FFC 瓶颈
        f_ffc = self.ffc_blocks(f2)

        # 上采样
        f_up = self.up1(f_ffc + f2)  # 残差连接
        f_up = self.up2(f_up)

        # 输出
        raw = self.conv_out(f_up)

        # mask-based blending: 有效区域保留原图，hole 区域用模型预测
        out = raw * (1.0 - mask) + x * mask

        return out

    def load_pretrained_ffc(self, state_dict):
        """加载预训练权重（仅更新存在的 key，便于迁移学习）。"""
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state and own_state[name].shape == param.shape:
                own_state[name].copy_(param)


def create_lama(pretrained_path=None):
    """创建 LaMa 模型，可选加载预训练权重。"""
    model = LaMaInpainting()
    if pretrained_path is not None:
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            state = checkpoint['state_dict']
        else:
            state = checkpoint
        model.load_pretrained_ffc(state)
    return model

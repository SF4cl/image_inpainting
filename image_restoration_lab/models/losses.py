"""图像修复损失函数集合。

包含：
- L1 损失（有效区域和缺失区域分开加权）
- Perceptual Loss (VGG-16)
- Style Loss (Gram 矩阵)
- WGAN-GP Adversarial Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    """基于 VGG-16 的感知损失。

    在多个特征层比较预测图和真实图的差异。
    """

    # VGG16 features 中每个命名 ReLU 层对应的全局索引（0-indexed）
    _LAYER_INDICES = {
        'relu1_1': 1,  'relu1_2': 3,
        'relu2_1': 6,  'relu2_2': 8,
        'relu3_1': 11, 'relu3_2': 13, 'relu3_3': 15,
        'relu4_1': 18, 'relu4_2': 20, 'relu4_3': 22,
        'relu5_1': 25, 'relu5_2': 27, 'relu5_3': 29,
    }

    def __init__(self, layers=None):
        super().__init__()
        if layers is None:
            layers = ['relu1_2', 'relu2_2', 'relu3_3']

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features

        self.slices = nn.ModuleList()
        indices = sorted(self._LAYER_INDICES[name] for name in layers)
        for idx in indices:
            self.slices.append(nn.Sequential(*vgg[:idx + 1]))

        # 冻结 VGG 权重
        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        """计算感知损失。"""
        # 归一化到 ImageNet 统计
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std

        loss = 0.0
        for slice_module in self.slices:
            pred_feat = slice_module(pred)
            target_feat = slice_module(target)
            loss += F.l1_loss(pred_feat, target_feat)

        return loss / len(self.slices)


class StyleLoss(nn.Module):
    """风格损失：比较 Gram 矩阵确保纹理一致性。"""

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        # 使用 relu2_2 和 relu3_3
        self.extract1 = nn.Sequential(*list(vgg[:9]))   # up to relu2_2
        self.extract2 = nn.Sequential(*list(vgg[:16]))  # up to relu3_3

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _gram_matrix(self, x):
        B, C, H, W = x.shape
        features = x.view(B, C, H * W)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (C * H * W)

    def forward(self, pred, target):
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std

        loss = 0.0
        for extractor in [self.extract1, self.extract2]:
            p_feat = extractor(pred)
            t_feat = extractor(target)
            loss += F.l1_loss(self._gram_matrix(p_feat), self._gram_matrix(t_feat))

        return loss


class InpaintingLoss(nn.Module):
    """图像修复组合损失函数。

    Args:
        hole_weight: 缺失区域的 L1 损失权重
        valid_weight: 有效区域的 L1 损失权重
        perceptual_weight: 感知损失权重
        style_weight: 风格损失权重
        use_perceptual: 是否启用感知损失
        use_style: 是否启用风格损失
    """

    def __init__(self, hole_weight=6.0, valid_weight=1.0,
                 perceptual_weight=0.1, style_weight=250.0,
                 use_perceptual=True, use_style=True):
        super().__init__()
        self.hole_weight = hole_weight
        self.valid_weight = valid_weight
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.use_perceptual = use_perceptual
        self.use_style = use_style

        if use_perceptual:
            self.perceptual_loss = VGGPerceptualLoss()
        if use_style:
            self.style_loss = StyleLoss()

    def forward(self, pred, target, mask):
        """计算组合损失。

        Args:
            pred: (B, 3, H, W) 预测图
            target: (B, 3, H, W) 真实图
            mask: (B, 1, H, W) 二值 mask, 1=有效区域, 0=缺失区域
        """
        loss_dict = {}

        # Hole L1: 仅缺失区域
        hole_region = 1.0 - mask
        loss_hole = F.l1_loss(pred * hole_region, target * hole_region)
        loss_dict['hole_l1'] = loss_hole.item() * self.hole_weight

        # Valid L1: 仅有效区域
        loss_valid = F.l1_loss(pred * mask, target * mask)
        loss_dict['valid_l1'] = loss_valid.item() * self.valid_weight

        total = self.hole_weight * loss_hole + self.valid_weight * loss_valid

        # 感知损失
        if self.use_perceptual:
            loss_perc = self.perceptual_loss(pred, target)
            loss_dict['perceptual'] = loss_perc.item() * self.perceptual_weight
            total += self.perceptual_weight * loss_perc

        # 风格损失
        if self.use_style:
            loss_style = self.style_loss(pred, target)
            loss_dict['style'] = loss_style.item() * self.style_weight
            total += self.style_weight * loss_style

        loss_dict['total'] = total.item()

        return total, loss_dict


class SimpleInpaintingLoss(nn.Module):
    """简化版损失（用于 U-Net）：L1 + 可选感知损失。"""

    def __init__(self, l1_weight=1.0, perceptual_weight=0.05):
        super().__init__()
        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
        self.perceptual = VGGPerceptualLoss(layers=['relu2_2', 'relu3_3'])

    def forward(self, pred, target, mask):
        loss_l1 = F.l1_loss(pred, target)
        total = self.l1_weight * loss_l1

        loss_dict = {'l1': loss_l1.item()}

        if self.perceptual_weight > 0:
            loss_perc = self.perceptual(pred, target)
            total += self.perceptual_weight * loss_perc
            loss_dict['perceptual'] = loss_perc.item()

        loss_dict['total'] = total.item()
        return total, loss_dict

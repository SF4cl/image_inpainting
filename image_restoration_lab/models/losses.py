"""图像修复损失函数集合。

包含:
- L1 损失（有效区域和缺失区域分开加权，使用 per-region reduction）
- Perceptual Loss (VGG-16)，支持 mask 空间加权
- Style Loss (Gram 矩阵)，支持 mask 空间加权
- WGAN-GP Adversarial Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    """基于 VGG-16 的感知损失，支持 mask 空间加权。"""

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

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target, mask=None):
        """计算感知损失，可选 mask 空间加权。

        Args:
            pred, target: (B, 3, H, W) 图像
            mask: (B, 1, H, W) 可选，1=有效区域, 0=hole。如果提供，仅对 hole 区域加权
        """
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std

        loss = 0.0
        for slice_module in self.slices:
            pred_feat = slice_module(pred)
            target_feat = slice_module(target)
            diff = torch.abs(pred_feat - target_feat)

            if mask is not None:
                mask_down = F.interpolate(mask, size=pred_feat.shape[2:],
                                          mode='bilinear', align_corners=False)
                mask_down = mask_down.expand(-1, pred_feat.shape[1], -1, -1)
                loss += (diff * mask_down).sum() / (mask_down.sum() + 1e-8)
            else:
                loss += diff.mean()

        return loss / len(self.slices)


class StyleLoss(nn.Module):
    """风格损失：比较 Gram 矩阵，支持 mask 空间加权。"""

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.extract1 = nn.Sequential(*list(vgg[:9]))   # up to relu2_2
        self.extract2 = nn.Sequential(*list(vgg[:16]))  # up to relu3_3

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _gram_matrix(self, x, mask=None):
        B, C, H, W = x.shape
        features = x.view(B, C, H * W)
        if mask is not None:
            # mask may be (B, C, H, W) from expand, take mean over channels
            if mask.shape[1] > 1:
                mask = mask[:, 0:1]  # all channels have same mask values
            mask_flat = mask.view(B, 1, H * W)
            features = features * mask_flat
        gram = torch.bmm(features, features.transpose(1, 2))
        denom = mask_flat.sum() if mask is not None else (C * H * W)
        return gram / (denom + 1e-8)

    def forward(self, pred, target, mask=None):
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std

        loss = 0.0
        for extractor in [self.extract1, self.extract2]:
            p_feat = extractor(pred)
            t_feat = extractor(target)

            if mask is not None:
                mask_down = F.interpolate(mask, size=p_feat.shape[2:],
                                          mode='nearest')
                mask_down = mask_down.expand(-1, p_feat.shape[1], -1, -1)
                gram_p = self._gram_matrix(p_feat, mask_down)
                gram_t = self._gram_matrix(t_feat, mask_down)
            else:
                gram_p = self._gram_matrix(p_feat)
                gram_t = self._gram_matrix(t_feat)

            loss += F.l1_loss(gram_p, gram_t)

        return loss


class InpaintingLoss(nn.Module):
    """图像修复组合损失函数（正确 per-region reduction）。

    Args:
        hole_weight: 缺失区域的 L1 损失权重
        valid_weight: 有效区域的 L1 损失权重
        perceptual_weight: 感知损失权重
        style_weight: 风格损失权重
    """

    def __init__(self, hole_weight=6.0, valid_weight=1.0,
                 perceptual_weight=0.1, style_weight=250.0):
        super().__init__()
        self.hole_weight = hole_weight
        self.valid_weight = valid_weight
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight

        self.perceptual_loss = VGGPerceptualLoss()
        self.style_loss = StyleLoss()

    def forward(self, pred, target, mask):
        """计算组合损失。mask: 1=有效区域, 0=缺失区域(hole)。"""
        loss_dict = {}
        hole_region = 1.0 - mask
        hole_count = hole_region.sum() + 1e-8
        valid_count = mask.sum() + 1e-8

        # Hole L1: per-region mean (仅在 hole 区域)
        loss_hole = (torch.abs(pred - target) * hole_region).sum() / hole_count
        loss_dict['hole_l1'] = loss_hole.item()

        # Valid L1: per-region mean (仅在有效区域)
        loss_valid = (torch.abs(pred - target) * mask).sum() / valid_count
        loss_dict['valid_l1'] = loss_valid.item()

        total = self.hole_weight * loss_hole + self.valid_weight * loss_valid

        # 感知损失: 对 hole 区域加权
        if self.perceptual_weight > 0:
            loss_perc = self.perceptual_loss(pred, target, mask=hole_region)
            loss_dict['perceptual'] = loss_perc.item()
            total += self.perceptual_weight * loss_perc

        # 风格损失: 对 hole 区域加权
        if self.style_weight > 0:
            loss_style = self.style_loss(pred, target, mask=hole_region)
            loss_dict['style'] = loss_style.item()
            total += self.style_weight * loss_style

        loss_dict['total'] = total.item()
        return total, loss_dict


class SimpleInpaintingLoss(nn.Module):
    """简化版损失（用于 U-Net）：per-region L1 + 可选感知损失。

    Args:
        hole_weight: hole 区域 L1 权重
        valid_weight: 有效区域 L1 权重
        perceptual_weight: 感知损失权重
    """

    def __init__(self, hole_weight=6.0, valid_weight=0.1, perceptual_weight=0.05):
        super().__init__()
        self.hole_weight = hole_weight
        self.valid_weight = valid_weight
        self.perceptual_weight = perceptual_weight
        self.perceptual = VGGPerceptualLoss(layers=['relu2_2', 'relu3_3'])

    def forward(self, pred, target, mask):
        hole_region = 1.0 - mask
        hole_count = hole_region.sum() + 1e-8
        valid_count = mask.sum() + 1e-8

        # Per-region L1
        loss_hole = (torch.abs(pred - target) * hole_region).sum() / hole_count
        loss_valid = (torch.abs(pred - target) * mask).sum() / valid_count

        total = self.hole_weight * loss_hole + self.valid_weight * loss_valid

        loss_dict = {
            'hole_l1': loss_hole.item(),
            'valid_l1': loss_valid.item(),
        }

        if self.perceptual_weight > 0:
            loss_perc = self.perceptual(pred, target, mask=hole_region)
            total += self.perceptual_weight * loss_perc
            loss_dict['perceptual'] = loss_perc.item()

        loss_dict['total'] = total.item()
        return total, loss_dict

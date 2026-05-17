"""图像修复 Dataset：加载损坏图、mask 和干净参考图。"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .transforms import get_train_transforms, get_val_transforms


class InpaintingDataset(Dataset):
    """图像修复数据集。

    目录结构:
        data_root/
        ├── clean/       # 干净参考图
        ├── damaged/     # 合成损坏图
        └── mask/        # 二值 mask (255=损坏区域, 0=有效区域)

    Args:
        data_root: 包含 clean/damaged/mask 子目录的路径
        image_size: 输出图像尺寸
        augment: 是否启用数据增强
    """

    def __init__(self, data_root, image_size=256, augment=False):
        self.data_root = data_root
        self.image_size = image_size
        self.augment = augment

        self.clean_dir = os.path.join(data_root, 'clean')
        self.damaged_dir = os.path.join(data_root, 'damaged')
        self.mask_dir = os.path.join(data_root, 'mask')

        self.filenames = sorted(os.listdir(self.clean_dir))
        self.filenames = [f for f in self.filenames
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        self.train_transform = get_train_transforms(image_size) if augment else get_val_transforms(image_size)
        self.val_transform = get_val_transforms(image_size)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        # 加载图像
        clean = np.array(Image.open(os.path.join(self.clean_dir, fname)).convert('RGB'))
        damaged = np.array(Image.open(os.path.join(self.damaged_dir, fname)).convert('RGB'))
        mask = np.array(Image.open(os.path.join(self.mask_dir, fname)).convert('L'))

        # 归一化到 [0, 255] uint8（albumentations 需要）
        if clean.max() <= 1.0:
            clean = (clean * 255).astype(np.uint8)
        if damaged.max() <= 1.0:
            damaged = (damaged * 255).astype(np.uint8)
        if mask.max() <= 1.0:
            mask = (mask * 255).astype(np.uint8)

        # 应用变换
        transform = self.train_transform if self.augment else self.val_transform
        augmented = transform(image=damaged, mask_image=mask, clean_image=clean)

        damaged_t = augmented['image']          # (3, H, W) float32 [0, 1]
        mask_t = augmented['mask_image']         # (H, W) uint8, 255=hole, 0=valid
        clean_t = augmented['clean_image']       # (3, H, W) float32 [0, 1]

        # mask: 'mask' target 保持 uint8，需手动转换
        mask_t = mask_t.float() / 255.0          # float [0,1], 1=hole, 0=valid
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        elif mask_t.ndim == 3 and mask_t.shape[0] == 3:
            mask_t = mask_t[0:1]

        # 翻转为模型格式: 1=有效区域, 0=hole
        mask_t = 1.0 - mask_t

        return damaged_t, mask_t, clean_t

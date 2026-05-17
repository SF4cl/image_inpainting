"""数据增强变换。"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size=256):
    """训练数据增强。

    对图像和 mask 做同步的空间变换，然后做像素级增强（仅对图像）。
    """
    return A.Compose([
        # 空间变换（图像和 mask 同时变换）
        A.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=15, p=0.3),

        # 像素级增强（仅对图像）
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.1),

        # 归一化到 [0, 1]
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
        ToTensorV2(),
    ], additional_targets={'mask_image': 'mask', 'clean_image': 'image'})


def get_val_transforms(image_size=256):
    """验证/测试变换（仅 resize + 归一化）。"""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
        ToTensorV2(),
    ], additional_targets={'mask_image': 'mask', 'clean_image': 'image'})

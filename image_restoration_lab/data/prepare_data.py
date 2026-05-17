#!/usr/bin/env python3
"""数据预处理脚本：从干净图像生成配对训练数据（损坏图 + mask + 干净图）。

对每张干净图像:
1. 生成多个不规则 mask
2. 用 mask 合成损坏图: damaged = clean * (1 - mask/255) + 白色填充 * (mask/255)
3. 保存 clean, damaged, mask 到输出目录
4. 可选的 train/val 划分
"""

import os
import sys
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mask_generator import generate_combined_mask, generate_mask_with_area


def parse_mask_ratios(ratios_str):
    """解析 mask 面积分布参数。

    格式: "min1,max1,prob1;min2,max2,prob2;..."
    """
    ratios = []
    for item in ratios_str.split(';'):
        parts = item.strip().split(',')
        if len(parts) == 3:
            ratios.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return ratios


def main():
    parser = argparse.ArgumentParser(description="Prepare damaged/clean/mask training pairs")
    parser.add_argument("--clean_root", type=str, required=True,
                        help="Root directory containing clean images")
    parser.add_argument("--output_root", type=str, required=True,
                        help="Output directory for processed dataset")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--variants", type=int, default=3,
                        help="Number of damaged variants per clean image")
    parser.add_argument("--split", action="store_true",
                        help="Split into train/val subdirectories")
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask_ratios", type=str, default=None,
                        help="Mask area distribution: 'min,max,prob;...' "
                             "e.g. '0.003,0.012,0.35;0.012,0.025,0.40'")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # 收集干净图像
    clean_root = Path(args.clean_root)
    if not clean_root.exists():
        print(f"ERROR: Clean root '{clean_root}' does not exist.")
        sys.exit(1)

    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']:
        image_files.extend(clean_root.glob(ext))
    image_files = sorted(image_files)

    if not image_files:
        print(f"ERROR: No images found in '{clean_root}'.")
        sys.exit(1)

    print(f"Found {len(image_files)} clean images in {clean_root}")

    # 确定输出结构
    if args.split:
        random.shuffle(image_files)
        n_train = int(len(image_files) * args.train_split)
        train_files = image_files[:n_train]
        val_files = image_files[n_train:]
        splits = [('train', train_files), ('val', val_files)]
    else:
        splits = [('', image_files)]

    # 解析 mask 面积分布
    if args.mask_ratios:
        mask_ratios = parse_mask_ratios(args.mask_ratios)
    else:
        mask_ratios = [
            [0.003, 0.012, 0.35],
            [0.012, 0.025, 0.40],
            [0.025, 0.050, 0.20],
            [0.050, 0.080, 0.05],
        ]

    # 按概率选择 mask 面积范围
    ratio_bins = [(r[0], r[1]) for r in mask_ratios]
    ratio_probs = [r[2] for r in mask_ratios]
    prob_sum = sum(ratio_probs)
    ratio_probs = [p / prob_sum for p in ratio_probs]

    for split_name, file_list in splits:
        base_dir = Path(args.output_root) / split_name
        clean_out = base_dir / 'clean'
        damaged_out = base_dir / 'damaged'
        mask_out = base_dir / 'mask'

        clean_out.mkdir(parents=True, exist_ok=True)
        damaged_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        desc = f"Processing {split_name}" if split_name else "Processing"
        for img_path in tqdm(file_list, desc=desc):
            # 加载并 resize 图像
            img = Image.open(img_path).convert('RGB')
            img = img.resize((args.image_size, args.image_size), Image.LANCZOS)
            img_arr = np.array(img, dtype=np.float32)

            base_name = img_path.stem

            for v_idx in range(args.variants):
                # 按概率选择 mask 面积范围
                if len(ratio_bins) > 0:
                    bin_idx = np.random.choice(len(ratio_bins), p=ratio_probs)
                    lo, hi = ratio_bins[bin_idx]
                    mask = generate_mask_with_area(args.image_size, lo, hi)
                else:
                    mask = generate_combined_mask(args.image_size)

                # 合成损坏图：在 mask 区域用白色填充
                mask_float = mask.astype(np.float32) / 255.0
                mask_3ch = np.stack([mask_float] * 3, axis=-1)
                damaged = img_arr * (1.0 - mask_3ch) + 255.0 * mask_3ch
                damaged = np.clip(damaged, 0, 255).astype(np.uint8)

                # 文件名
                variant_name = f"{base_name}_v{v_idx:02d}.png"

                Image.fromarray(img_arr.astype(np.uint8)).save(clean_out / variant_name)
                Image.fromarray(damaged).save(damaged_out / variant_name)
                Image.fromarray(mask).save(mask_out / variant_name)

        print(f"  {split_name or 'data'}: {len(file_list)} images × {args.variants} variants = "
              f"{len(file_list) * args.variants} samples")

    print(f"\nDone! Processed data saved to {args.output_root}")

    if args.split:
        print(f"  Train: {(args.output_root)}/train/")
        print(f"  Val:   {(args.output_root)}/val/")
        # 统计信息
        for split_name in ['train', 'val']:
            clean_dir = Path(args.output_root) / split_name / 'clean'
            n = len(list(clean_dir.glob('*.png')))
            print(f"  {split_name}: {n} samples")


if __name__ == "__main__":
    main()

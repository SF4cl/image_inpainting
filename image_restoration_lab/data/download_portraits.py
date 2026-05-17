#!/usr/bin/env python3
"""下载人物肖像数据集: CelebA-HQ (via HuggingFace)."""

import os
import sys
import argparse
from pathlib import Path
from io import BytesIO
from PIL import Image
from tqdm import tqdm


def download_celeba_hq(output_dir, image_size=256, max_images=None):
    """下载 CelebA-HQ 并 resize 到目标尺寸。

    使用 HuggingFace datasets 库流式下载。
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Installing datasets...")
        os.system(f"{sys.executable} -m pip install datasets -q")
        from datasets import load_dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading CelebA-HQ from HuggingFace (korexyz/celeba-hq-256x256)...")
    dataset = load_dataset("korexyz/celeba-hq-256x256", split="train", streaming=True)

    count = 0
    for sample in tqdm(dataset, desc="Downloading CelebA-HQ"):
        if max_images and count >= max_images:
            break

        img = sample['image']  # PIL Image, already 256x256
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(output_dir / f"celeba_{count:05d}.png")
        count += 1

    print(f"Downloaded {count} images to {output_dir}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Download portrait datasets")
    parser.add_argument("--dataset", type=str, default="celeba_hq",
                        choices=["celeba_hq"])
    parser.add_argument("--output", type=str, default="./data/celeba_hq")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_images", type=int, default=None,
                        help="Max images (default: all 30000)")
    args = parser.parse_args()

    if args.dataset == "celeba_hq":
        download_celeba_hq(args.output, args.image_size, args.max_images)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""下载中国古代艺术数据集。

支持:
- muraldh: 敦煌壁画 (MuralDH, ~7.7GB, 5000+ images, 真实损伤标注)
- sapgan: 中国山水画 (SAPGAN, 2192 images, 512x512)
"""

import os
import sys
import argparse
import zipfile
import urllib.request
from pathlib import Path
from io import BytesIO
from PIL import Image
from tqdm import tqdm


MURALDH_URL = "https://datadryad.org/stash/share/54nDWVNBmWGHR2KtApHxA9aC_XpJSXEW2jQwxf3P3MA"
SAPGAN_REPO = "https://github.com/alicex2020/Chinese-Landscape-Painting-Dataset.git"


def download_muraldh(output_dir, image_size=256):
    """下载 MuralDH 敦煌壁画数据集。

    从 Dryad 下载 zip，解压，resize 到统一尺寸。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / "MuralDH.zip"

    if not zip_path.exists():
        print(f"Downloading MuralDH from {MURALDH_URL} ...")
        print("NOTE: MuralDH is ~7.7GB. Download may take a while.")
        print(f"If automatic download fails, manually download from:")
        print(f"  {MURALDH_URL}")
        print(f"  and save to {zip_path}")
        try:
            urllib.request.urlretrieve(MURALDH_URL, zip_path)
        except Exception as e:
            print(f"Auto-download failed: {e}")
            print(f"Please manually download to: {zip_path}")
            return 0
    else:
        print(f"MuralDH zip already exists at {zip_path}")

    # 解压
    extract_dir = output_dir / "muraldh_raw"
    if not extract_dir.exists() or not list(extract_dir.iterdir()):
        print(f"Extracting MuralDH to {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)
        print(f"Extracted {len(list(extract_dir.rglob('*.png')))} PNG files")

    # Resize 并整理
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    png_files = list(extract_dir.rglob("*.png")) + list(extract_dir.rglob("*.jpg"))
    if not png_files:
        print("No image files found in extracted data")
        return 0

    print(f"Resizing {len(png_files)} images to {image_size}x{image_size} ...")
    count = 0
    for img_path in tqdm(png_files, desc="Processing MuralDH"):
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((image_size, image_size), Image.LANCZOS)
            img.save(images_dir / f"muraldh_{count:05d}.png")
            count += 1
        except Exception as e:
            print(f"  Skipping {img_path}: {e}")

    print(f"MuralDH: {count} images saved to {images_dir}")
    return count


def download_sapgan(output_dir, image_size=256):
    """下载并处理 Chinese Landscape Painting Dataset (SAPGAN)。

    通过 git clone 获取 2192 张中国山水画。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = output_dir / "Chinese-Landscape-Painting-Dataset"
    if not repo_dir.exists():
        print(f"Cloning SAPGAN dataset from {SAPGAN_REPO} ...")
        os.system(f"git clone --depth 1 {SAPGAN_REPO} {repo_dir}")
    else:
        print(f"SAPGAN repo already exists at {repo_dir}")

    # 查找图像
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    img_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG']
    all_images = []
    for ext in img_extensions:
        all_images.extend(repo_dir.rglob(ext))

    if not all_images:
        print("Looking for images in subdirectories...")
        for subdir_name in ['data', 'images', 'dataset', 'landscape']:
            subdir = repo_dir / subdir_name
            if subdir.exists():
                for ext in img_extensions:
                    all_images.extend(subdir.rglob(ext))

    if not all_images:
        print("No images found. Checking repo structure...")
        for item in repo_dir.iterdir():
            print(f"  {item}")
        return 0

    print(f"Found {len(all_images)} images. Resizing to {image_size}x{image_size} ...")
    count = 0
    for img_path in tqdm(all_images, desc="Processing SAPGAN"):
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((image_size, image_size), Image.LANCZOS)
            img.save(images_dir / f"sapgan_{count:05d}.png")
            count += 1
        except Exception as e:
            print(f"  Skipping {img_path}: {e}")

    print(f"SAPGAN: {count} images saved to {images_dir}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Download ancient Chinese art datasets")
    parser.add_argument("--dataset", type=str, default="muraldh",
                        choices=["muraldh", "sapgan", "all"])
    parser.add_argument("--output", type=str, default="./data/ancient_art")
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()

    if args.dataset == "muraldh":
        download_muraldh(f"{args.output}/muraldh", args.image_size)
    elif args.dataset == "sapgan":
        download_sapgan(f"{args.output}/sapgan", args.image_size)
    elif args.dataset == "all":
        d1 = download_muraldh(f"{args.output}/muraldh", args.image_size)
        d2 = download_sapgan(f"{args.output}/sapgan", args.image_size)
        print(f"\nTotal: {d1 + d2} images")


if __name__ == "__main__":
    main()

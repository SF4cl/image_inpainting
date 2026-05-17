#!/usr/bin/env python3
"""下载 DIV2K 数据集。

数据来源: https://data.vision.ee.ethz.ch/cvl/DIV2K/

使用方法:
    python data/download_dataset.py --dataset div2k --output ./data/div2k
"""

import os
import sys
import argparse
import zipfile
import urllib.request
from pathlib import Path


DIV2K_URLS = {
    'train': {
        'url': 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip',
        'expected_size': None,
    },
    'valid': {
        'url': 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip',
        'expected_size': None,
    },
}


def download_file(url, dest_path, desc=""):
    """下载文件并显示进度条。"""
    dest_path = Path(dest_path)
    if dest_path.exists():
        print(f"  {desc} already exists, checking...")
        try:
            with zipfile.ZipFile(dest_path, 'r') as zf:
                if zf.testzip() is None:
                    print(f"  {desc} valid zip, skipping download")
                    return True
                else:
                    print(f"  {desc} zip corrupted, re-downloading...")
        except Exception:
            print(f"  {desc} not a valid zip, re-downloading...")

    print(f"  Downloading {desc} from {url} ...")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            bar_len = 30
            filled = int(bar_len * pct / 100)
            bar = '█' * filled + '░' * (bar_len - filled)
            sys.stdout.write(f'\r    [{bar}] {pct:.1f}% ')
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, dest_path, _progress)
        print()
        return True
    except Exception as e:
        print(f"\n  ERROR downloading {desc}: {e}")
        return False


def extract_zip(zip_path, extract_to, flat=True):
    """解压 zip 文件。

    Args:
        zip_path: zip 文件路径
        extract_to: 解压目标目录
        flat: 如果为 True，将子目录中的文件展平到目标目录
    """
    print(f"  Extracting {Path(zip_path).name} to {extract_to} ...")
    extract_to = Path(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        # 检查是否需要展平
        members = zf.namelist()
        # 检查是否所有文件都在同一个子目录下
        top_dirs = set()
        for m in members:
            parts = m.split('/')
            if len(parts) > 1 and parts[0]:
                top_dirs.add(parts[0])

        if flat and len(top_dirs) == 1:
            # 展平: 跳过子目录前缀
            prefix = list(top_dirs)[0] + '/'
            for m in members:
                if m.endswith('/'):
                    continue
                rel_name = m[len(prefix):]
                target_path = extract_to / rel_name
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(target_path, 'wb') as dst:
                    dst.write(src.read())
        else:
            zf.extractall(extract_to)

    print(f"  Extracted {len([m for m in members if not m.endswith('/')])} files")


def main():
    parser = argparse.ArgumentParser(description="Download datasets for image inpainting")
    parser.add_argument("--dataset", type=str, default="div2k",
                        choices=["div2k"],
                        help="Dataset to download")
    parser.add_argument("--output", type=str, default="./data/div2k",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "div2k":
        print("Downloading DIV2K dataset...")
        for split in ['train', 'valid']:
            info = DIV2K_URLS[split]
            zip_name = Path(info['url']).name
            zip_path = output_dir / zip_name

            success = download_file(info['url'], zip_path, desc=f"DIV2K {split}")
            if not success:
                print(f"\nFailed to download DIV2K {split}. "
                      f"Please manually download from {info['url']} "
                      f"and place it in {output_dir}/")
                continue

            extract_dir = output_dir / split
            extract_zip(zip_path, extract_dir)

        print(f"\nDIV2K dataset ready at {output_dir}/")
        print(f"  Train: {output_dir}/train/ ({_count_images(output_dir / 'train')} images)")
        print(f"  Valid: {output_dir}/valid/ ({_count_images(output_dir / 'valid')} images)")


def _count_images(directory):
    if not directory.exists():
        return 0
    return len([f for f in directory.iterdir()
                if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp')])


if __name__ == "__main__":
    main()

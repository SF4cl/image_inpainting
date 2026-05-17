"""定量指标计算：PSNR, SSIM, LPIPS，支持按 mask 大小分组分析。"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import InpaintingDataset
from models.unet import PartialConvUNet
from models.lama import LaMaInpainting


def _load_model(model_type, checkpoint_path, device):
    if model_type == 'unet':
        model = PartialConvUNet(in_channels=4, out_channels=3)
    else:
        model = LaMaInpainting(in_channels=4, out_channels=3)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get('model_state_dict', checkpoint)
    # 处理 key 前缀差异
    new_state = {}
    for k, v in state.items():
        if k.startswith('model.'):
            k = k[6:]
        new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()
    return model


def compute_all_metrics(data_root, checkpoint_path, model_type='unet',
                        image_size=256, batch_size=8, device='cuda',
                        compute_lpips=True):
    """计算所有定量指标。"""

    dataset = InpaintingDataset(data_root, image_size=image_size, augment=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    model = _load_model(model_type, checkpoint_path, device)

    # LPIPS
    lpips_fn = None
    if compute_lpips:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net='alex').to(device)
            lpips_fn.eval()
        except ImportError:
            print("[WARNING] lpips not installed, skipping LPIPS computation")

    results = {'psnr': [], 'ssim': [], 'lpips': [], 'mask_ratio': []}

    for damaged, mask, clean in tqdm(dataloader, desc=f"Evaluating {model_type}"):
        damaged = damaged.to(device)
        mask = mask.to(device)
        clean = clean.to(device)

        with torch.no_grad():
            pred = model(damaged, mask)
        pred = torch.clamp(pred, 0, 1)

        for i in range(pred.shape[0]):
            p = pred[i].cpu().permute(1, 2, 0).numpy()
            g = clean[i].cpu().permute(1, 2, 0).numpy()
            m = mask[i].cpu().permute(1, 2, 0).numpy()

            # PSNR
            results['psnr'].append(peak_signal_noise_ratio(g, p, data_range=1.0))

            # SSIM
            results['ssim'].append(structural_similarity(
                g, p, channel_axis=2, data_range=1.0, win_size=7))

            # Mask ratio
            hole_ratio = 1.0 - m.mean()
            results['mask_ratio'].append(float(hole_ratio))

            # LPIPS
            if lpips_fn is not None:
                p_t = pred[i:i+1].to(device)
                g_t = clean[i:i+1].to(device)
                lpips_val = lpips_fn(g_t, p_t).item()
                results['lpips'].append(lpips_val)

    return results


def analyze_by_mask_size(results, bins=None):
    """按 mask 大小分组分析指标。"""
    if bins is None:
        bins = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]

    ratios = np.array(results['mask_ratio'])
    analysis = {}

    for lo, hi in bins:
        indices = (ratios >= lo) & (ratios < hi)
        count = indices.sum()
        if count == 0:
            continue

        bucket_name = f"{lo:.0%}-{hi:.0%}"
        analysis[bucket_name] = {
            'count': int(count),
            'psnr_mean': np.mean(np.array(results['psnr'])[indices]),
            'ssim_mean': np.mean(np.array(results['ssim'])[indices]),
        }
        if results.get('lpips'):
            analysis[bucket_name]['lpips_mean'] = np.mean(
                np.array(results['lpips'])[indices])

    return analysis


def compare_models(data_root, unet_ckpt, lama_ckpt, image_size=256, device='cuda'):
    """对比两个模型的定量指标。"""
    print("=" * 60)
    print("Evaluating U-Net...")
    unet_results = compute_all_metrics(
        data_root, unet_ckpt, model_type='unet',
        image_size=image_size, device=device)

    print("\nEvaluating LaMa...")
    lama_results = compute_all_metrics(
        data_root, lama_ckpt, model_type='lama',
        image_size=image_size, device=device)

    # 汇总
    print("\n" + "=" * 60)
    print("Overall Comparison:")
    print("-" * 40)
    print(f"{'Metric':<12} {'U-Net':<15} {'LaMa':<15}")
    print("-" * 40)
    print(f"{'PSNR':<12} {np.mean(unet_results['psnr']):.2f} ± {np.std(unet_results['psnr']):.2f}    "
          f"{np.mean(lama_results['psnr']):.2f} ± {np.std(lama_results['psnr']):.2f}")
    print(f"{'SSIM':<12} {np.mean(unet_results['ssim']):.4f} ± {np.std(unet_results['ssim']):.4f}    "
          f"{np.mean(lama_results['ssim']):.4f} ± {np.std(lama_results['ssim']):.4f}")
    if unet_results.get('lpips') and lama_results.get('lpips'):
        print(f"{'LPIPS':<12} {np.mean(unet_results['lpips']):.4f} ± {np.std(unet_results['lpips']):.4f}    "
              f"{np.mean(lama_results['lpips']):.4f} ± {np.std(lama_results['lpips']):.4f}")

    # 按 mask 大小分组
    print("\n" + "=" * 60)
    print("Per-Mask-Size Analysis (PSNR):")
    print("-" * 50)
    unet_analysis = analyze_by_mask_size(unet_results)
    lama_analysis = analyze_by_mask_size(lama_results)
    all_buckets = sorted(set(list(unet_analysis.keys()) + list(lama_analysis.keys())))
    print(f"{'Mask Size':<12} {'U-Net':<12} {'LaMa':<12} {'N':<8}")
    print("-" * 50)
    for bucket in all_buckets:
        u_psnr = unet_analysis.get(bucket, {}).get('psnr_mean', float('nan'))
        l_psnr = lama_analysis.get(bucket, {}).get('psnr_mean', float('nan'))
        count = unet_analysis.get(bucket, {}).get('count', 0)
        print(f"{bucket:<12} {u_psnr:.2f}        {l_psnr:.2f}        {count:<8}")

    return unet_results, lama_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--unet_ckpt", type=str, default=None)
    parser.add_argument("--lama_ckpt", type=str, default=None)
    parser.add_argument("--model_type", type=str, default='unet',
                        choices=['unet', 'lama'])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--device", type=str, default='cuda')
    args = parser.parse_args()

    if args.unet_ckpt and args.lama_ckpt:
        compare_models(args.data_root, args.unet_ckpt, args.lama_ckpt,
                       image_size=args.image_size, device=args.device)
    elif args.checkpoint:
        results = compute_all_metrics(
            args.data_root, args.checkpoint, model_type=args.model_type,
            image_size=args.image_size, device=args.device)
        print(f"\n{args.model_type} - PSNR: {np.mean(results['psnr']):.2f} ± {np.std(results['psnr']):.2f}")
        print(f"{args.model_type} - SSIM: {np.mean(results['ssim']):.4f} ± {np.std(results['ssim']):.4f}")
        analysis = analyze_by_mask_size(results)
        print("\nPer-Mask-Size Analysis:")
        for bucket, stats in analysis.items():
            print(f"  {bucket}: PSNR={stats['psnr_mean']:.2f}, SSIM={stats['ssim_mean']:.4f}, N={stats['count']}")
    else:
        print("Please specify --unet_ckpt and --lama_ckpt for comparison, or --checkpoint for single model evaluation")

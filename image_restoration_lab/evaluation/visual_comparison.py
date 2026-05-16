"""生成可视化对比图：damaged / U-Net / LaMa / Ground Truth 四联对比。"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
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
    new_state = {}
    for k, v in state.items():
        if k.startswith('model.'):
            k = k[6:]
        new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()
    return model


def tensor_to_image(tensor):
    """ (3, H, W) float tensor [0,1] -> (H, W, 3) uint8 """
    arr = tensor.cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return arr


def make_comparison_grid(damaged, unet_pred, lama_pred, clean, border_width=2):
    """生成 4 联对比图：Damaged | U-Net | LaMa | Ground Truth。"""
    border_color = (128, 128, 128)
    H, W = damaged.shape[:2]

    panel_w = W + 2 * border_width
    panel_h = H

    def add_border(img):
        """给图像加底部灰色边框来区分面板。"""
        result = np.ones((panel_h, panel_w, 3), dtype=np.uint8) * 128
        start_x = border_width
        result[:, start_x:start_x + W] = img
        return result

    panels = [
        add_border(damaged),
        add_border(unet_pred),
        add_border(lama_pred),
        add_border(clean),
    ]

    grid = np.concatenate(panels, axis=1)

    # 添加标签条（底部）
    label_h = 30
    label_bar = np.ones((label_h, grid.shape[1], 3), dtype=np.uint8) * 240
    labels = ['Damaged', 'U-Net', 'LaMa', 'Ground Truth']
    for i, label in enumerate(labels):
        x_start = i * panel_w + border_width
        # 简单方式：不做实际文字渲染，用颜色区分
        label_bar[:, i * panel_w:(i + 1) * panel_w] = {
            'Damaged': (255, 220, 220),
            'U-Net': (220, 220, 255),
            'LaMa': (220, 255, 220),
            'Ground Truth': (255, 255, 220),
        }[label]

    grid = np.concatenate([grid, label_bar], axis=0)

    return grid


def generate_comparisons(data_root, unet_ckpt, lama_ckpt, output_dir,
                         image_size=256, num_samples=10, device='cuda'):
    """生成并排对比图。"""

    os.makedirs(output_dir, exist_ok=True)

    dataset = InpaintingDataset(data_root, image_size=image_size, augment=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    # 加载模型
    print("Loading U-Net...")
    unet = _load_model('unet', unet_ckpt, device)
    print("Loading LaMa...")
    lama = _load_model('lama', lama_ckpt, device)

    samples_done = 0
    for damaged, mask, clean in tqdm(dataloader, desc="Generating comparisons"):
        if samples_done >= num_samples:
            break

        damaged = damaged.to(device)
        mask = mask.to(device)

        with torch.no_grad():
            unet_pred = unet(damaged, mask)
            lama_pred = lama(damaged, mask)

        unet_pred = torch.clamp(unet_pred, 0, 1)
        lama_pred = torch.clamp(lama_pred, 0, 1)

        # 转换为图像
        damaged_img = tensor_to_image(damaged[0])
        unet_img = tensor_to_image(unet_pred[0])
        lama_img = tensor_to_image(lama_pred[0])
        clean_img = tensor_to_image(clean[0])

        grid = make_comparison_grid(damaged_img, unet_img, lama_img, clean_img)

        out_path = os.path.join(output_dir, f"comparison_{samples_done+1:02d}.png")
        Image.fromarray(grid).save(out_path)
        samples_done += 1

    print(f"Generated {samples_done} comparison images to {output_dir}")


def generate_test_image_result(test_image_path, unet_ckpt, lama_ckpt, output_dir,
                               image_size=256, device='cuda'):
    """对验收测试图生成修复结果。"""
    os.makedirs(output_dir, exist_ok=True)

    # 加载原图
    original = Image.open(test_image_path).convert('RGB')
    orig_w, orig_h = original.size

    # 缩放到模型输入尺寸
    img_resized = original.resize((image_size, image_size), Image.BILINEAR)
    img_arr = np.array(img_resized, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0).to(device)

    # 对于测试图，我们需要一个 mask。测试图本身就是损坏图，
    # 所以我们需要检测损坏区域或让用户手动提供 mask。
    # 这里创建一个全 1 mask（假设整张图都需要处理）
    #  或使用简单的方法检测划痕/污渍
    mask = _detect_damage_heuristic(img_arr)

    mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0).to(device)

    # 加载模型
    unet = _load_model('unet', unet_ckpt, device)
    lama = _load_model('lama', lama_ckpt, device)

    with torch.no_grad():
        unet_pred = unet(img_tensor, mask_tensor)
        lama_pred = lama(img_tensor, mask_tensor)

    unet_pred = torch.clamp(unet_pred[0], 0, 1)
    lama_pred = torch.clamp(lama_pred[0], 0, 1)

    # 保存结果
    unet_img = Image.fromarray(tensor_to_image(unet_pred))
    lama_img = Image.fromarray(tensor_to_image(lama_pred))

    # 放大回原尺寸
    unet_img = unet_img.resize((orig_w, orig_h), Image.LANCZOS)
    lama_img = lama_img.resize((orig_w, orig_h), Image.LANCZOS)

    unet_img.save(os.path.join(output_dir, "test_unet_result.png"))
    lama_img.save(os.path.join(output_dir, "test_lama_result.png"))
    original.save(os.path.join(output_dir, "test_original.png"))

    # 并排对比
    comparison = np.concatenate([
        np.array(original),
        np.array(unet_img),
        np.array(lama_img),
    ], axis=1)
    Image.fromarray(comparison).save(os.path.join(output_dir, "test_comparison.png"))

    print(f"Test image results saved to {output_dir}")


def _detect_damage_heuristic(img_arr, threshold=0.8):
    """启发式检测损坏区域。

    检测非常亮（划痕）、非常暗（污渍）的区域作为候选 mask。
    """
    H, W = img_arr.shape[:2]
    gray = np.mean(img_arr, axis=2)

    # 非常亮（接近白色划痕）或非常暗（接近黑色污渍）
    bright = gray > threshold
    dark = gray < (1.0 - threshold)

    combined = bright | dark

    # 形态学膨胀扩大检测区域
    from scipy import ndimage
    struct = np.ones((3, 3))
    combined = ndimage.binary_dilation(combined, structure=struct, iterations=2)

    # 转换为 float mask: 1=valid, 0=damaged
    mask = (~combined).astype(np.float32)
    return mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True,
                        choices=['compare', 'test_image'])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--test_image", type=str, default=None)
    parser.add_argument("--unet_ckpt", type=str, required=True)
    parser.add_argument("--lama_ckpt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/visual_comparisons")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--device", type=str, default='cuda')
    args = parser.parse_args()

    if args.mode == 'compare':
        if not args.data_root:
            parser.error("--data_root required for 'compare' mode")
        generate_comparisons(
            args.data_root, args.unet_ckpt, args.lama_ckpt,
            args.output_dir, args.image_size, args.num_samples, args.device)
    elif args.mode == 'test_image':
        if not args.test_image:
            parser.error("--test_image required for 'test_image' mode")
        generate_test_image_result(
            args.test_image, args.unet_ckpt, args.lama_ckpt,
            args.output_dir, args.image_size, args.device)

"""单张图像推理脚本。可指定模型和 mask，输出修复结果。"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.unet import PartialConvUNet
from models.lama import LaMaInpainting
from data.mask_generator import generate_combined_mask


def infer_single(model, image, mask, device='cuda'):
    """单张图像推理。"""
    model.eval()

    # 准备输入
    img_tensor = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0).to(device)
    mask_tensor = torch.from_numpy(mask).float()
    if mask_tensor.ndim == 2:
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
    else:
        mask_tensor = mask_tensor.unsqueeze(0)
    mask_tensor = mask_tensor.to(device)

    if mask_tensor.max() > 1:
        mask_tensor = mask_tensor / 255.0

    with torch.no_grad():
        pred = model(img_tensor, mask_tensor)

    pred = torch.clamp(pred[0], 0, 1)
    pred_arr = pred.cpu().permute(1, 2, 0).numpy()
    pred_arr = (pred_arr * 255).astype(np.uint8)

    return pred_arr


def main():
    parser = argparse.ArgumentParser(description="Single image inpainting inference")
    parser.add_argument("--input", type=str, required=True,
                        help="Input damaged image path")
    parser.add_argument("--output", type=str, required=True,
                        help="Output inpainted image path")
    parser.add_argument("--model_type", type=str, default='lama',
                        choices=['unet', 'lama'])
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Model checkpoint path")
    parser.add_argument("--mask", type=str, default=None,
                        help="Optional damage mask path (0=valid, 255=damaged). "
                             "It will be converted to model mask 1=valid, 0=damaged.")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--device", type=str, default='cuda')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'

    # 加载模型
    if args.model_type == 'unet':
        model = PartialConvUNet(in_channels=4, out_channels=3)
    else:
        model = LaMaInpainting(in_channels=4, out_channels=3)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint.get('model_state_dict', checkpoint)
    new_state = {}
    for k, v in state.items():
        if k.startswith('model.'):
            k = k[6:]
        new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()

    print(f"Loaded {args.model_type} from {args.checkpoint}")

    # 加载图像
    img = Image.open(args.input).convert('RGB')
    orig_w, orig_h = img.size
    img_resized = img.resize((args.image_size, args.image_size), Image.BILINEAR)
    img_arr = np.array(img_resized, dtype=np.float32) / 255.0

    # 加载或生成 mask
    if args.mask:
        mask_img = Image.open(args.mask).convert('L')
        mask_img = mask_img.resize((args.image_size, args.image_size), Image.NEAREST)
        damage_mask = np.array(mask_img, dtype=np.float32) / 255.0
        mask_arr = 1.0 - damage_mask
    else:
        print("No mask provided, generating a random irregular mask for demo...")
        damage_mask = generate_combined_mask(args.image_size, seed=42).astype(np.float32) / 255.0
        mask_arr = 1.0 - damage_mask

    # 推理
    result = infer_single(model, img_arr, mask_arr, device)

    # 放大回原尺寸
    result_img = Image.fromarray(result)
    result_img = result_img.resize((orig_w, orig_h), Image.LANCZOS)

    result_img.save(args.output)
    print(f"Result saved to {args.output}")


if __name__ == "__main__":
    main()

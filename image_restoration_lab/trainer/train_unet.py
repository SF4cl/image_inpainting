"""U-Net + Partial Convolution 训练脚本。"""

import os
import sys
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import InpaintingDataset
from models.unet import PartialConvUNet
from models.losses import SimpleInpaintingLoss
from trainer.base_trainer import BaseTrainer


class UNetTrainer(BaseTrainer):
    def __init__(self, model, train_loader, val_loader, device='cuda',
                 lr=1e-4, lr_min=1e-6, hole_weight=6.0, valid_weight=0.1,
                 perceptual_weight=0.05,
                 log_dir='results/logs/unet',
                 checkpoint_dir='results/checkpoints/unet'):
        super().__init__(model, train_loader, val_loader, device=device,
                         log_dir=log_dir, checkpoint_dir=checkpoint_dir)

        self.criterion = SimpleInpaintingLoss(
            hole_weight=hole_weight,
            valid_weight=valid_weight,
            perceptual_weight=perceptual_weight,
        ).to(device)
        self.optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=150, eta_min=lr_min
        )

    def train_epoch(self):
        losses = []
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        for i, (damaged, mask, clean) in enumerate(pbar):
            damaged = damaged.to(self.device)
            mask = mask.to(self.device)
            clean = clean.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(damaged, mask)
            loss, loss_dict = self.criterion(pred, clean, mask)
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            if i % 10 == 0:
                self.global_step += 1
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f'train/{k}_step', v, self.global_step)
                self.writer.flush()

        self.scheduler.step()
        return losses

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_psnr = 0.0
        total_hole_psnr = 0.0
        total_valid_psnr = 0.0
        total_ssim = 0.0
        num_samples = 0

        for damaged, mask, clean in self.val_loader:
            damaged = damaged.to(self.device)
            mask = mask.to(self.device)
            clean = clean.to(self.device)

            pred = self.model(damaged, mask)
            pred = torch.clamp(pred, 0, 1)

            for i in range(pred.shape[0]):
                total_psnr += self.compute_psnr(pred[i], clean[i]).item()
                hole_psnr, valid_psnr = self.compute_psnr_masked(
                    pred[i:i+1], clean[i:i+1], mask[i:i+1])
                total_hole_psnr += hole_psnr.item()
                total_valid_psnr += valid_psnr.item()
                num_samples += 1

        n = num_samples if num_samples > 0 else 1
        return {
            'psnr': total_psnr / n,
            'psnr_hole': total_hole_psnr / n,
            'psnr_valid': total_valid_psnr / n,
        }


def main():
    parser = argparse.ArgumentParser(description="Train U-Net for Image Inpainting")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Processed dataset root (single dataset)")
    parser.add_argument("--data_roots", type=str, default=None,
                        help="Comma-separated processed dataset roots (multi-dataset)")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--hole_weight", type=float, default=6.0)
    parser.add_argument("--valid_weight", type=float, default=0.1)
    parser.add_argument("--perceptual_weight", type=float, default=0.05)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 数据集: 支持单路径或逗号分隔多路径
    if args.data_roots:
        roots = [r.strip() for r in args.data_roots.split(',')]
    elif args.data_root:
        roots = [args.data_root]
    else:
        parser.error("Either --data_root or --data_roots must be specified")

    train_datasets = []
    val_datasets = []
    for r in roots:
        train_path = os.path.join(r, 'train')
        val_path = os.path.join(r, 'val')
        if os.path.isdir(train_path):
            train_datasets.append(InpaintingDataset(train_path, image_size=args.image_size, augment=True))
        if os.path.isdir(val_path):
            val_datasets.append(InpaintingDataset(val_path, image_size=args.image_size, augment=False))

    if not train_datasets:
        print("ERROR: No train datasets found")
        return

    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_dataset = ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    print(f"Datasets: {', '.join(roots)}")
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size // 2,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 模型
    model = PartialConvUNet(in_channels=4, out_channels=3, base_ch=64)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 训练器
    trainer = UNetTrainer(
        model, train_loader, val_loader, device=device,
        lr=args.lr, lr_min=1e-6,
        hole_weight=args.hole_weight,
        valid_weight=args.valid_weight,
        perceptual_weight=args.perceptual_weight,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train(args.epochs)


if __name__ == "__main__":
    main()

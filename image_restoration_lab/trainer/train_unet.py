"""U-Net + Partial Convolution 训练脚本。"""

import os
import sys
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import InpaintingDataset
from models.unet import PartialConvUNet
from models.losses import SimpleInpaintingLoss
from trainer.base_trainer import BaseTrainer


class UNetTrainer(BaseTrainer):
    def __init__(self, model, train_loader, val_loader, device='cuda',
                 lr=1e-4, lr_min=1e-6, l1_weight=1.0, perceptual_weight=0.05,
                 log_dir='results/logs/unet',
                 checkpoint_dir='results/checkpoints/unet'):
        super().__init__(model, train_loader, val_loader, device=device,
                         log_dir=log_dir, checkpoint_dir=checkpoint_dir)

        self.criterion = SimpleInpaintingLoss(
            l1_weight=l1_weight,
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

            # 每 10 步记录 loss 到 TensorBoard
            if i % 10 == 0:
                self.global_step += 1
                self.writer.add_scalar('train/loss_step', loss.item(), self.global_step)
                self.writer.flush()

        self.scheduler.step()
        return losses

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_psnr = 0.0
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
                num_samples += 1

        return {
            'psnr': total_psnr / num_samples if num_samples > 0 else 0,
        }


def main():
    parser = argparse.ArgumentParser(description="Train U-Net for Image Inpainting")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Processed dataset root (contains clean/damaged/mask dirs)")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 数据集
    train_dataset = InpaintingDataset(
        os.path.join(args.data_root, 'train'), image_size=args.image_size, augment=True)
    val_dataset = InpaintingDataset(
        os.path.join(args.data_root, 'val'), image_size=args.image_size, augment=False)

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
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train(args.epochs)


if __name__ == "__main__":
    main()

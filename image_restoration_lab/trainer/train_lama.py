"""LaMa (Large Mask Inpainting) 训练脚本。

支持：
- 多数据集 (ConcatDataset via --data_roots)
- WGAN-GP 对抗训练
- Per-region PSNR 监控
"""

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
from models.lama import LaMaInpainting
from models.discriminators import PatchGANDiscriminator
from models.losses import InpaintingLoss
from trainer.base_trainer import BaseTrainer


class LaMaTrainer(BaseTrainer):
    def __init__(self, model, discriminator, train_loader, val_loader, device='cuda',
                 lr=3e-5, d_lr=1e-4, hole_weight=6.0, valid_weight=1.0,
                 perceptual_weight=0.1, style_weight=250.0, gan_weight=0.1,
                 log_dir='results/logs/lama',
                 checkpoint_dir='results/checkpoints/lama'):
        super().__init__(model, train_loader, val_loader, device=device,
                         log_dir=log_dir, checkpoint_dir=checkpoint_dir)

        self.discriminator = discriminator.to(device)

        self.criterion = InpaintingLoss(
            hole_weight=hole_weight,
            valid_weight=valid_weight,
            perceptual_weight=perceptual_weight,
            style_weight=style_weight,
        ).to(device)
        self.gan_weight = gan_weight

        self.g_optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
        self.d_optimizer = optim.Adam(discriminator.parameters(), lr=d_lr, betas=(0.9, 0.999))
        self.g_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.g_optimizer, mode='max', factor=0.5, patience=5)
        self.d_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.d_optimizer, mode='max', factor=0.5, patience=5)

    def _gradient_penalty(self, real, fake, mask):
        """WGAN-GP 梯度惩罚。"""
        B = real.shape[0]
        alpha = torch.rand(B, 1, 1, 1).to(self.device)
        interpolates = alpha * real + (1 - alpha) * fake
        interpolates.requires_grad_(True)

        d_interpolates = self.discriminator(interpolates, mask)
        gradients = torch.autograd.grad(
            outputs=d_interpolates, inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True, retain_graph=True,
        )[0]

        gradients = gradients.view(B, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        return gradient_penalty

    def train_epoch(self):
        g_losses = []
        d_losses = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        for i, (damaged, mask, clean) in enumerate(pbar):
            damaged = damaged.to(self.device)
            mask = mask.to(self.device)
            clean = clean.to(self.device)

            # === 训练判别器 ===
            self.d_optimizer.zero_grad()

            with torch.no_grad():
                fake = self.model(damaged, mask)

            d_real = self.discriminator(clean, mask)
            d_fake = self.discriminator(fake.detach(), mask)

            gp = self._gradient_penalty(clean, fake.detach(), mask)
            d_loss = d_fake.mean() - d_real.mean() + 10.0 * gp
            d_loss.backward()
            self.d_optimizer.step()

            d_losses.append(d_loss.item())

            # === 训练生成器 ===
            self.g_optimizer.zero_grad()

            pred = self.model(damaged, mask)
            recon_loss, loss_dict = self.criterion(pred, clean, mask)

            d_fake_for_g = self.discriminator(pred, mask)
            g_gan_loss = -d_fake_for_g.mean()

            g_loss = recon_loss + self.gan_weight * g_gan_loss
            g_loss.backward()
            self.g_optimizer.step()

            g_losses.append(g_loss.item())
            pbar.set_postfix({'G': f'{g_loss.item():.4f}', 'D': f'{d_loss.item():.4f}'})

            if i % 10 == 0:
                self.global_step += 1
                self.writer.add_scalar('train/g_loss_step', g_loss.item(), self.global_step)
                self.writer.add_scalar('train/d_loss_step', d_loss.item(), self.global_step)
                self.writer.flush()

        return {'g_loss': g_losses, 'd_loss': d_losses}

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_psnr = 0.0
        total_hole_psnr = 0.0
        total_valid_psnr = 0.0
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

    def train(self, num_epochs):
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            self.model.train()
            self.discriminator.train()

            losses = self.train_epoch()

            # 记录
            avg_g = sum(losses['g_loss']) / len(losses['g_loss'])
            avg_d = sum(losses['d_loss']) / len(losses['d_loss'])
            self.writer.add_scalar('train/g_loss', avg_g, epoch)
            self.writer.add_scalar('train/d_loss', avg_d, epoch)

            if (epoch + 1) % self.val_every == 0:
                val_metrics = self.validate()
                self.metrics_history.append({'epoch': epoch, **val_metrics})
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f'val/{k}', v, epoch)

                if val_metrics.get('psnr', 0) > self.best_psnr:
                    self.best_psnr = val_metrics['psnr']
                    self.best_epoch = epoch
                    self.save_checkpoint('best.pt')

                self.g_scheduler.step(val_metrics['psnr'])
                self.d_scheduler.step(val_metrics['psnr'])

                # 保存验证样本
                self.save_validation_samples(epoch)

            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch+1:04d}.pt')

            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"G Loss: {avg_g:.4f} | D Loss: {avg_d:.4f} | "
                  f"Best PSNR: {self.best_psnr:.2f} (epoch {self.best_epoch+1})")

        self.save_checkpoint('last.pt')
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description="Train LaMa for Image Inpainting")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Processed training data root (single dataset)")
    parser.add_argument("--data_roots", type=str, default=None,
                        help="Comma-separated processed dataset roots (multi-dataset)")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--gan_weight", type=float, default=0.1)
    parser.add_argument("--hole_weight", type=float, default=6.0)
    parser.add_argument("--valid_weight", type=float, default=1.0)
    parser.add_argument("--perceptual_weight", type=float, default=0.1)
    parser.add_argument("--style_weight", type=float, default=250.0)
    parser.add_argument("--stage", type=str, default='div2k',
                        help="Training stage name (used in logs)")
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
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # 模型
    model = LaMaInpainting(in_channels=4, out_channels=3)
    discriminator = PatchGANDiscriminator(in_channels=4)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 训练器
    trainer = LaMaTrainer(
        model, discriminator, train_loader, val_loader, device=device,
        lr=args.lr, gan_weight=args.gan_weight,
        hole_weight=args.hole_weight,
        valid_weight=args.valid_weight,
        perceptual_weight=args.perceptual_weight,
        style_weight=args.style_weight,
        log_dir=f'results/logs/lama_{args.stage}',
        checkpoint_dir=f'results/checkpoints/lama_{args.stage}',
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train(args.epochs)


if __name__ == "__main__":
    main()

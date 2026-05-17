"""训练器基类：包含通用的训练循环、验证、checkpoint 管理。"""

import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class BaseTrainer:
    """通用训练器。

    Args:
        model: PyTorch 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 计算设备
        log_dir: TensorBoard 日志目录
        checkpoint_dir: 模型保存目录
        save_every: 每 N 个 epoch 保存一次
        val_every: 每 N 个 epoch 验证一次
    """

    def __init__(self, model, train_loader, val_loader, device='cuda',
                 log_dir='results/logs', checkpoint_dir='results/checkpoints',
                 save_every=10, val_every=5):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_every = save_every
        self.val_every = val_every
        self.checkpoint_dir = checkpoint_dir

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)

        self.current_epoch = 0
        self.global_step = 0
        self.best_psnr = 0.0
        self.best_epoch = 0
        self.metrics_history = []

    def train_epoch(self):
        """训练一个 epoch — 子类必须实现。"""
        raise NotImplementedError

    def validate(self):
        """验证 — 子类必须实现。"""
        raise NotImplementedError

    def compute_psnr(self, pred, target):
        """计算 PSNR。"""
        mse = torch.mean((pred - target) ** 2)
        if mse < 1e-10:
            return 100.0
        return 20 * torch.log10(1.0 / torch.sqrt(mse))

    def compute_psnr_masked(self, pred, target, mask):
        """计算 hole 和 valid 区域的分别 PSNR。

        Args:
            pred, target: (B, 3, H, W), mask: (B, 1, H, W) 1=valid, 0=hole

        Returns:
            hole_psnr, valid_psnr
        """
        hole_region = 1.0 - mask
        hole_count = hole_region.sum() + 1e-8
        valid_count = mask.sum() + 1e-8

        hole_mse = ((pred - target) ** 2 * hole_region).sum() / hole_count
        valid_mse = ((pred - target) ** 2 * mask).sum() / valid_count

        hole_psnr = 20 * torch.log10(1.0 / torch.sqrt(hole_mse + 1e-10))
        valid_psnr = 20 * torch.log10(1.0 / torch.sqrt(valid_mse + 1e-10))
        return hole_psnr, valid_psnr

    def save_validation_samples(self, epoch, output_dir='results/samples'):
        """保存一批验证样本的对比图。"""
        os.makedirs(output_dir, exist_ok=True)
        self.model.eval()

        try:
            damaged, mask, clean = next(iter(self.val_loader))
        except StopIteration:
            return

        damaged = damaged.to(self.device)
        mask = mask.to(self.device)
        clean = clean.to(self.device)

        with torch.no_grad():
            pred = self.model(damaged, mask)
        pred = torch.clamp(pred, 0, 1)

        # 保存最多 4 个样本
        num = min(4, damaged.shape[0])
        for i in range(num):
            d_img = (damaged[i].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            p_img = (pred[i].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            c_img = (clean[i].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            grid = np.concatenate([d_img, p_img, c_img], axis=1)
            Image.fromarray(grid).save(
                os.path.join(output_dir, f'epoch_{epoch+1:04d}_sample_{i+1}.png'))

    def train(self, num_epochs):
        """完整训练循环。"""
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            # 训练
            self.model.train()
            train_losses = self.train_epoch()

            # 日志
            avg_loss = sum(train_losses) / len(train_losses) if train_losses else 0
            self.writer.add_scalar('train/loss_epoch', avg_loss, epoch)
            self.writer.flush()

            # 验证
            if (epoch + 1) % self.val_every == 0:
                val_metrics = self.validate()
                self.metrics_history.append({'epoch': epoch, **val_metrics})

                for k, v in val_metrics.items():
                    self.writer.add_scalar(f'val/{k}', v, epoch)
                self.writer.flush()

                # 追踪最佳 PSNR
                if val_metrics.get('psnr', 0) > self.best_psnr:
                    self.best_psnr = val_metrics['psnr']
                    self.best_epoch = epoch
                    self.save_checkpoint('best.pt')

                # 保存验证样本
                self.save_validation_samples(epoch)

            # 保存 checkpoint
            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch+1:04d}.pt')

            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"Train Loss: {avg_loss:.4f} | "
                  f"Best PSNR: {self.best_psnr:.2f} (epoch {self.best_epoch+1})")

        self.save_checkpoint('last.pt')
        self.writer.close()
        print(f"Training complete. Best PSNR: {self.best_psnr:.2f} at epoch {self.best_epoch+1}")

    def save_checkpoint(self, filename):
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'best_psnr': self.best_psnr,
            'best_epoch': self.best_epoch,
        }, path)

    def load_checkpoint(self, path, reset_epoch=True):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if not reset_epoch:
            self.current_epoch = checkpoint.get('epoch', 0) + 1
        self.best_psnr = checkpoint.get('best_psnr', 0.0)
        self.best_epoch = checkpoint.get('best_epoch', 0)
        print(f"Loaded checkpoint from {path} (epoch {checkpoint['epoch']}, PSNR {self.best_psnr:.2f})")

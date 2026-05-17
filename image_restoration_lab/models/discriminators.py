"""PatchGAN 判别器（用于 LaMa 的对抗训练）。"""

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """PatchGAN 判别器：判断图像每个 patch 是真实还是生成。

    输入图像 + mask 拼接后的 4 通道，输出 (B, 1, H/16, W/16) 的置信度图。

    Args:
        in_channels: 输入通道数 (RGB image + mask = 4)
        base_ch: 基础通道数
        n_layers: 卷积层数
    """

    def __init__(self, in_channels=4, base_ch=64, n_layers=3):
        super().__init__()

        layers = [
            nn.Conv2d(in_channels, base_ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        ch = base_ch
        for i in range(n_layers):
            ch_next = min(ch * 2, 512)
            layers += [
                nn.Conv2d(ch, ch_next, 4, stride=2 if i < n_layers - 1 else 1, padding=1),
                nn.BatchNorm2d(ch_next),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = ch_next

        layers.append(nn.Conv2d(ch, 1, 4, padding=1))

        self.model = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, img, mask):
        inp = torch.cat([img, mask], dim=1)
        return self.model(inp)

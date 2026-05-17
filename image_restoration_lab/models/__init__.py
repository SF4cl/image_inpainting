"""图像修复模型。"""

from .unet import PartialConvUNet
from .lama import LaMaInpainting
from .losses import InpaintingLoss

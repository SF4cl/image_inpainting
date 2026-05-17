# 图像修复 (Image Inpainting) 实验项目

基于深度学习的图像修复实验，实现并对比 **U-Net (Partial Convolution)** 和 **LaMa (FFC)** 两种方法，用于古画划痕/污渍/缺失区域的自动修复。

## 项目结构

```
hw/
├── setup.py                          # 一键环境配置脚本
├── .gitignore
└── image_restoration_lab/
    ├── requirements.txt              # Python 依赖
    ├── environment.yml               # Conda 环境定义
    ├── config/config.yaml            # 超参数配置
    ├── data/                         # 数据处理
    │   ├── prepare_data.py           # 数据预处理（合成损坏）
    │   ├── download_dataset.py       # DIV2K 下载脚本
    │   ├── dataset.py                # PyTorch Dataset
    │   ├── mask_generator.py         # 不规则 mask 生成
    │   └── transforms.py             # 数据增强
    ├── models/                       # 模型定义
    │   ├── unet.py                   # U-Net + Partial Convolution
    │   ├── lama.py                   # LaMa (Large Mask Inpainting)
    │   ├── ffc.py                    # Fast Fourier Convolution
    │   ├── discriminators.py         # PatchGAN 判别器
    │   └── losses.py                 # 损失函数
    ├── trainer/                      # 训练
    │   ├── train_unet.py             # U-Net 训练入口
    │   ├── train_lama.py             # LaMa 训练入口
    │   └── base_trainer.py           # 训练器基类
    ├── evaluation/                   # 评测
    │   ├── compute_metrics.py        # PSNR/SSIM/LPIPS 指标
    │   └── visual_comparison.py      # 可视化对比 & 验收测试
    ├── inference/infer.py            # 单张图像推理
    └── scripts/
        ├── train_all.sh              # 一键训练流程
        └── evaluate_all.sh           # 一键评测流程
```

## 环境配置

### 硬件要求

| 配置 | 最低 | 推荐 |
|------|------|------|
| GPU | NVIDIA GPU 4GB VRAM | 8GB+ VRAM |
| RAM | 8 GB | 16 GB+ |
| 磁盘 | 20 GB | 50 GB+ |

本实验在 **RTX 4060 Laptop (8GB VRAM)** 上完成训练。

### 一键安装

```bash
# 在项目根目录 (hw/) 下运行
python setup.py --venv     # 创建虚拟环境并安装所有依赖
# 或
python setup.py --conda    # 使用 conda 环境
```

安装完成后会自动验证所有依赖是否正常。

### 手动安装

```bash
# 1. 创建虚拟环境
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# 2. 安装 PyTorch (根据你的 CUDA 版本选择)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. 安装其余依赖
pip install -r image_restoration_lab/requirements.txt
```

### 验证

```bash
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')
"
```

## 数据集

### 下载 DIV2K

```bash
python data/download_dataset.py --dataset div2k --output ./data/div2k
```

自动下载并解压 `DIV2K_train_HR.zip` (800张, ~4.5GB) 和 `DIV2K_valid_HR.zip` (100张, ~120MB)。

如自动下载失败，手动从 https://data.vision.ee.ethz.ch/cvl/DIV2K/ 下载放入 `./data/div2k/`。

### 合成损坏数据

训练需要配对数据 (干净图, 损坏图, mask)，通过脚本自动合成：

```bash
python data/prepare_data.py \
    --clean_root ./data/div2k/train \
    --output_root ./data/processed_div2k \
    --image_size 256 \
    --variants 3 \
    --split
```

| 参数 | 说明 |
|------|------|
| `--clean_root` | 干净图像目录 |
| `--output_root` | 输出目录 |
| `--image_size` | 输出图像尺寸（默认 256） |
| `--variants` | 每张原图生成的损坏版本数 |
| `--split` | 自动划分 train/val（默认 8:2） |

输出目录结构：

```
data/processed_div2k/
├── clean/       # 干净参考图
├── damaged/     # 合成损坏图
├── mask/        # 二值 mask (255=损坏区域)
├── train.txt    # 训练集文件列表
└── val.txt      # 验证集文件列表
```

## 模型

### U-Net + Partial Convolution（基线）

- 论文: Liu et al., "Image Inpainting for Irregular Holes Using Partial Convolutions", ECCV 2018
- 结构: 5层编码器-解码器 + 跳跃连接
- 核心: PartialConv2d 仅对有效像素做卷积，避免损坏区域污染
- 损失: L1 + Perceptual Loss (VGG-16)
- 参数量: ~30M

### LaMa - Large Mask Inpainting（SOTA 对比）

- 论文: Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022
- 结构: ResNet-50 骨干 + FFC 瓶颈
- 核心: Fast Fourier Convolution 在频域做卷积，获得全局感受野
- 损失: Hole L1 + Valid L1 + Perceptual + Style + WGAN-GP Adversarial
- 参数量: ~50M

### 对比

| 维度 | U-Net | LaMa |
|------|-------|------|
| 感受野 | 有限 | 全局（频域操作） |
| 大孔洞修复 | 模糊 | 清晰、纹理合理 |
| 小划痕修复 | 良好 | 良好 |
| 训练速度 | ~3-5h | ~6-10h |
| 显存占用 | 较低 (batch=16) | 较高 (batch=4) |

## 训练

### 超参数

见 `config/config.yaml`，关键参数：

**U-Net**: batch_size=16, epochs=150, lr=1e-4  
**LaMa**: batch_size=4, epochs=100, lr=3e-5

### 一键训练

```bash
bash scripts/train_all.sh
```

依次执行：数据预处理 → U-Net 训练 → LaMa 训练。

### 手动训练

```bash
# U-Net
python trainer/train_unet.py \
    --data_root ./data/processed_div2k \
    --image_size 256 \
    --batch_size 16 \
    --epochs 150 \
    --lr 1e-4

# LaMa
python trainer/train_lama.py \
    --data_root ./data/processed_div2k \
    --image_size 256 \
    --batch_size 4 \
    --epochs 100 \
    --lr 3e-5
```

### 断点续训

```bash
python trainer/train_unet.py \
    --data_root ./data/processed_div2k \
    --resume results/checkpoints/unet/epoch_0050.pt \
    --epochs 150
```

### 训练监控

```bash
tensorboard --logdir results/logs --port 6006
```

浏览器打开 `http://localhost:6006` 查看 loss 和 PSNR 曲线。

### 训练产出

```
results/checkpoints/
├── unet/
│   ├── best.pt          # 验证集 PSNR 最优权重
│   └── epoch_0010.pt    # 每 10 epoch 保存
└── lama_div2k/
    └── best.pt
```

## 评测

### 一键评测

```bash
bash scripts/evaluate_all.sh
```

### 定量指标

双模型对比：

```bash
python evaluation/compute_metrics.py \
    --data_root ./data/processed_div2k/val \
    --unet_ckpt results/checkpoints/unet/best.pt \
    --lama_ckpt results/checkpoints/lama_div2k/best.pt \
    --image_size 256
```

输出 PSNR、SSIM、LPIPS 及按 mask 尺寸分组的对比结果。

### 可视化对比

```bash
python evaluation/visual_comparison.py \
    --mode compare \
    --data_root ./data/processed_div2k/val \
    --unet_ckpt results/checkpoints/unet/best.pt \
    --lama_ckpt results/checkpoints/lama_div2k/best.pt \
    --output_dir results/visual_comparisons \
    --num_samples 10
```

### 验收测试图推理

```bash
python evaluation/visual_comparison.py \
    --mode test_image \
    --test_image ../course_lab_reference/course_lab_data/image_restoration/test/damaged/img_inpainting.jpg \
    --unet_ckpt results/checkpoints/unet/best.pt \
    --lama_ckpt results/checkpoints/lama_div2k/best.pt \
    --output_dir results/test_results
```

## 单张推理

```bash
python inference/infer.py \
    --input path/to/damaged.jpg \
    --output path/to/result.jpg \
    --model_type lama \
    --checkpoint results/checkpoints/lama_div2k/best.pt \
    --mask path/to/mask.png \
    --image_size 256
```

| 参数 | 说明 |
|------|------|
| `--input` | 输入图像 |
| `--output` | 输出路径 |
| `--model_type` | `unet` 或 `lama` |
| `--checkpoint` | 模型权重路径 |
| `--mask` | mask 图像（可选，不提供则自动生成演示 mask） |
| `--image_size` | 模型输入尺寸 |

## 常见问题

### 显存不足 (OOM)

- 减小 `--batch_size`：U-Net 16→8，LaMa 4→2
- 减小 `--image_size`：256→128（需重新预处理数据）
- LaMa 训练时降低 `--gan_weight` 或设为 0 关闭 GAN

### CUDA not available

```bash
# 确认 PyTorch 是 CUDA 版本
python -c "import torch; print(torch.__version__)"
# 应显示 +cu 后缀，如 2.6.0+cu126

# 如果不是，重新安装
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### pip 代理错误 (Windows)

```bash
# 关闭系统代理后重试
powershell -Command "Set-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -Name ProxyEnable -Value 0"
pip install -r requirements.txt
```

### 训练 Loss 不下降

1. 检查数据：随机取一个 batch 可视化，确认 damaged/clean 对应正确
2. 检查 mask 值域是否符合模型预期
3. 降低 `--lr`

### DIV2K 下载太慢

手动访问 https://data.vision.ee.ethz.ch/cvl/DIV2K/ 下载 zip 文件，放入 `./data/div2k/`，再运行 `download_dataset.py` 会自动跳过下载直接解压。

## 参考资料

- LaMa 论文: Suvorov et al., WACV 2022
- Partial Convolution 论文: Liu et al., ECCV 2018
- U-Net 论文: Ronneberger et al., MICCAI 2015
- DIV2K 数据集: https://data.vision.ee.ethz.ch/cvl/DIV2K/
- LaMa 官方实现: https://github.com/advimman/lama

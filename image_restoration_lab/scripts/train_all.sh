#!/bin/bash
# 单阶段训练完整流程（DIV2K）

set -e

# 配置
DIV2K_DATA="${DIV2K_DATA:-./data/processed_div2k_light}"
IMAGE_SIZE=256
UNET_EPOCHS=150
LAMA_EPOCHS=100

echo "=============================================="
echo "  Image Inpainting Training Pipeline (DIV2K)"
echo "=============================================="

# 阶段 1: DIV2K 数据集处理
if [ ! -d "$DIV2K_DATA/train" ]; then
    echo "[Step 1] Preparing DIV2K data..."
    python data/prepare_data.py \
        --clean_root ./data/div2k/train \
        --output_root "$DIV2K_DATA" \
        --image_size $IMAGE_SIZE \
        --variants 3 \
        --split
fi

# 阶段 2: U-Net 训练
echo "[Step 2] Training U-Net on DIV2K..."
python trainer/train_unet.py \
    --data_root "$DIV2K_DATA" \
    --image_size $IMAGE_SIZE \
    --batch_size 16 \
    --epochs $UNET_EPOCHS \
    --lr 1e-4

# 阶段 3: LaMa 训练
echo "[Step 3] Training LaMa on DIV2K..."
python trainer/train_lama.py \
    --data_root "$DIV2K_DATA" \
    --image_size $IMAGE_SIZE \
    --batch_size 4 \
    --epochs $LAMA_EPOCHS \
    --lr 3e-5 \
    --stage div2k

echo ""
echo "=============================================="
echo "  Training Complete!"
echo "=============================================="
echo "U-Net checkpoint: results/checkpoints/unet/best.pt"
echo "LaMa checkpoint:  results/checkpoints/lama_div2k/best.pt"

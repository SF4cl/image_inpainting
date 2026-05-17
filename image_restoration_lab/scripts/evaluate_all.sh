#!/bin/bash
# 完整评测流程

set -e

DATA_ROOT="./data/processed_div2k/val"
TEST_IMAGE="../course_lab_reference/course_lab_data/image_restoration/test/damaged/img_inpainting.jpg"
UNET_CKPT="results/checkpoints/unet/best.pt"
LAMA_CKPT="results/checkpoints/lama_div2k/best.pt"

echo "=============================================="
echo "  Evaluation Pipeline"
echo "=============================================="

# 1. 定量指标对比
echo "[Step 1] Computing quantitative metrics..."
python evaluation/compute_metrics.py \
    --data_root "$DATA_ROOT" \
    --unet_ckpt "$UNET_CKPT" \
    --lama_ckpt "$LAMA_CKPT" \
    --image_size 256

# 2. 生成并排对比图
echo "[Step 2] Generating visual comparisons..."
python evaluation/visual_comparison.py \
    --mode compare \
    --data_root "$DATA_ROOT" \
    --unet_ckpt "$UNET_CKPT" \
    --lama_ckpt "$LAMA_CKPT" \
    --output_dir results/visual_comparisons \
    --num_samples 10

# 3. 验收测试图推理
echo "[Step 3] Running inference on test image..."
python evaluation/visual_comparison.py \
    --mode test_image \
    --test_image "$TEST_IMAGE" \
    --unet_ckpt "$UNET_CKPT" \
    --lama_ckpt "$LAMA_CKPT" \
    --output_dir results/test_results

echo ""
echo "=============================================="
echo "  Evaluation Complete!"
echo "=============================================="
echo "Comparison images: results/visual_comparisons/"
echo "Test results:      results/test_results/"

"""不规则 mask 生成器。

基于论文: Liu et al., "Image Inpainting for Irregular Holes Using Partial Convolutions", ECCV 2018.
生成随机的、不规则的、类似划痕和污渍的 mask。
"""

import numpy as np
import cv2


def generate_mask(image_size, max_vertex=16, max_length=120, max_brush_width=40,
                  min_lines=0, max_lines=8, min_circles=1, max_circles=5,
                  max_circle_radius=50):
    """生成单个不规则 mask (uint8, 0=valid, 255=hole)。

    Args:
        image_size: 图像尺寸 (int)
        max_vertex: 每条线最大顶点数
        max_length: 每条线最大长度
        max_brush_width: 最大画笔宽度
        min_lines, max_lines: 随机线条数量范围
        min_circles, max_circles: 随机圆形数量范围
        max_circle_radius: 最大圆形半径

    Returns:
        mask: (H, W) uint8, 0=有效区域, 255=损坏区域
    """
    mask = np.zeros((image_size, image_size), dtype=np.uint8)

    # 随机线条（模拟划痕）
    num_lines = np.random.randint(min_lines, max_lines + 1)
    for _ in range(num_lines):
        num_vertex = np.random.randint(2, max_vertex + 1)
        start_x = np.random.randint(0, image_size)
        start_y = np.random.randint(0, image_size)
        brush_width = np.random.randint(8, max_brush_width + 1)

        for _ in range(num_vertex):
            angle = np.random.uniform(0, 2 * np.pi)
            length = np.random.randint(10, max_length + 1)
            end_x = min(max(int(start_x + length * np.cos(angle)), 0), image_size - 1)
            end_y = min(max(int(start_y + length * np.sin(angle)), 0), image_size - 1)

            cv2.line(mask, (start_x, start_y), (end_x, end_y), 255, brush_width)
            start_x, start_y = end_x, end_y

    # 随机圆形（模拟污渍/斑点）
    num_circles = np.random.randint(min_circles, max_circles + 1)
    for _ in range(num_circles):
        cx = np.random.randint(0, image_size)
        cy = np.random.randint(0, image_size)
        radius = np.random.randint(5, max_circle_radius + 1)
        cv2.circle(mask, (cx, cy), radius, 255, -1)

    return mask


def generate_combined_mask(image_size, seed=None):
    """生成一个合并了多种形状的 mask，保证有最小损坏面积。

    Args:
        image_size: 图像尺寸
        seed: 随机种子（可选）

    Returns:
        mask: (H, W) uint8, 0=有效区域, 255=损坏区域
    """
    if seed is not None:
        np.random.seed(seed)

    mask = generate_mask(
        image_size,
        max_vertex=14,
        max_length=100,
        max_brush_width=36,
        min_lines=2,
        max_lines=6,
        min_circles=2,
        max_circles=5,
        max_circle_radius=45,
    )

    # 确保至少有一定比例的损坏区域 (>0.3%)
    hole_ratio = mask.mean() / 255.0
    if hole_ratio < 0.003:
        # 加一个较大的圆形确保最小面积
        cx = np.random.randint(20, image_size - 20)
        cy = np.random.randint(20, image_size - 20)
        radius = np.random.randint(15, 40)
        cv2.circle(mask, (cx, cy), radius, 255, -1)

    return mask


def generate_mask_with_area(image_size, min_ratio, max_ratio, max_attempts=50):
    """生成面积在指定范围内的 mask。

    Args:
        image_size: 图像尺寸
        min_ratio: 最小孔洞面积比例
        max_ratio: 最大孔洞面积比例
        max_attempts: 最大尝试次数

    Returns:
        mask: (H, W) uint8 或 None（如果无法生成）
    """
    for _ in range(max_attempts):
        mask = generate_combined_mask(image_size)
        ratio = mask.mean() / 255.0
        if min_ratio <= ratio <= max_ratio:
            return mask

    # 回退：返回最后一次生成的 mask
    return mask

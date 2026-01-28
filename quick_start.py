# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
from craft_text_detector import Craft
from tqdm import tqdm
from glob import glob
import argparse

def fix_upside_down(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    _, bin_img = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    h, w = bin_img.shape

    top = bin_img[:h // 2]
    bottom = bin_img[h // 2:]

    # 特征 1：墨迹数量
    top_ink = np.sum(top > 0)
    bottom_ink = np.sum(bottom > 0)

    # 特征 2：重心
    ys, xs = np.where(bin_img > 0)
    centroid_y = ys.mean() / h if len(ys) > 0 else 0.5

    # 特征 3：边缘复杂度
    edges = cv2.Canny(gray, 50, 150)
    top_edge = np.sum(edges[:h // 2] > 0)
    bottom_edge = np.sum(edges[h // 2:] > 0)

    score = 0

    if bottom_ink > top_ink * 1.1:
        score += 1
    if centroid_y > 0.52:
        score += 1
    if bottom_edge > top_edge * 1.05:
        score += 1

    # 三个特征中，至少两个认为“倒”
    if score >= 2:
        crop = cv2.rotate(crop, cv2.ROTATE_180)

    return crop

# def detect_and_crop_handwritten(image_path: str, craft: Craft, ocr: PaddleOCR, crop_extend_rate: float = 0.04):
def detect_and_crop_handwritten(image_path: str, output_file: str, craft: Craft, crop_extend_rate: float = 0.04):
    """
    使用 CRAFT 文本检测模型检测图像中的手写文本区域，
    并对检测到的文本行进行旋转校正和裁剪保存。

    Args:
        image_path: 输入图像的文件路径
        output_file: 输出裁剪后图像的全文件名路径
        craft: 已初始化的 CRAFT 文本检测模型实例
        crop_extend_rate: 裁剪区域的扩展比例，默认为 0.04 (4%)
    """
    # 读取待处理的图片
    img_original = cv2.imread(image_path)
    img = img_original.copy()
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    h, w = img.shape[:2] # 获取图片尺寸
    """
    使用 CRAFT 模型检测图片中的文本区域
        - 返回结果包含检测到的文本框坐标 (boxes) 和热力图等信息
        - 这一步会将np.ndarray img对象打上标记
        - boxes: 是一个列表，每个元素是一个 (4, 2) 的数组，表示识别到的一个文本框的四个顶点坐标
    """
    prediction_result = craft.detect_text(img)
    boxes = prediction_result["boxes"]
    """
    对每一行文本进行旋转校正并裁剪
    """
    # 将所有 box 的顶点合并成一个大集合
    all_pts = np.vstack(boxes)  # N x 2 的坐标数组

    # 计算包含这一行所有点的最小外接矩形 (MinAreaRect), 返回值: ((中心x, 中心y), (宽, 高), 旋转角度)
    rect = cv2.minAreaRect(all_pts)
    (cx, cy), (rw, rh), angle = rect

    # 调整角度和宽高，确保矩形是“横向”的. 如果计算出的宽度小于高度，说明角度是竖向的，需要旋转 90 度
    if rw < rh:
        angle += 90
        rw, rh = rh, rw

    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    # 对原图进行仿射变换（旋转），使其变正
    rotated = cv2.warpAffine(img_original, M, (w, h))
    # 计算裁剪区域的坐标
    x = int(cx - rw / 2)
    y = int(cy - rh / 2)
    rw = int(rw)
    rh = int(rh)

    # 边界检查，防止裁剪区域超出图像范围
    x = max(0, x)
    y = max(0, y)
    if x + rw > w:
        rw = w - x
    if y + rh > h:
        rh = h - y

    # 执行裁剪
    y_extend = int(h * crop_extend_rate)
    x_extend = int(w * crop_extend_rate * 2)
    crop = rotated[y - y_extend:y + rh + y_extend, x - x_extend:x + rw + x_extend]

    crop = fix_upside_down(crop)
    # 保存裁剪后的行图片
    cv2.imwrite(output_file, crop)

def main():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('input', help='')
    parser.add_argument('output', help='')
    args = parser.parse_args()
    craft = Craft(output_dir= None,
                text_threshold=0.3,
                link_threshold=0.2,
                low_text=0.2,
                cuda=False)
    detect_and_crop_handwritten(args.input, args.output, craft)

if __name__ == "__main__":
    main()
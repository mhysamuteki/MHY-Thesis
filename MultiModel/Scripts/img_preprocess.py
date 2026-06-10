import cv2
import numpy as np
import os
from skimage import exposure

input_folder = 'data/test'
output_folder = 'leads_output'
os.makedirs(output_folder, exist_ok=True)

# 🟩 替换为你提供的区域坐标
lead_rois = {
    'I': [46, 260, 116, 1626],
    'II': [254, 486, 140, 1626],
    'III': [488, 724, 142, 1624],
    'aVR': [736, 970, 142, 1624],
    'aVL': [948, 1198, 136, 1626],
    'aVF': [1202, 1432, 136, 1624],
    'V1': [54, 256, 1634, 3152],
    'V2': [258, 490, 1628, 3150],
    'V3': [490, 704, 1632, 3148],
    'V4': [700, 970, 1630, 3150],
    'V5': [958, 1192, 1634, 3154],
    'V6': [1216, 1448, 1630, 3152],
}

# 获取所有图像
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for img_name in image_files:
    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f"❌ 跳过无法读取: {img_name}")
        continue

    for lead, (top, bottom, left, right) in lead_rois.items():
        roi = img[top:bottom, left:right]

        # ===== 去网格（红色线）=====
        roi_no_grid = roi.copy()
        mask_red = (roi_no_grid[:, :, 2] > 180) & (roi_no_grid[:, :, 1] < 100) & (roi_no_grid[:, :, 0] < 100)
        roi_no_grid[mask_red] = [255, 255, 255]  # 替换为白色

        # ===== 灰度处理 =====
        gray = cv2.cvtColor(roi_no_grid, cv2.COLOR_BGR2GRAY)

        # ===== 自适应直方图均衡（增强）=====
        gray_eq = exposure.equalize_adapthist(gray, clip_limit=0.03)
        gray_eq = (gray_eq * 255).astype(np.uint8)

        # ===== 二值化（增强对比）=====
        _, binary = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # ===== 保存 =====
        lead_dir = os.path.join(output_folder, lead)
        os.makedirs(lead_dir, exist_ok=True)

        out_path = os.path.join(lead_dir, img_name)
        cv2.imwrite(out_path, binary)

    print(f"✅ 完成处理: {img_name}")

print("\n🎉 所有 ECG 图像已裁剪、去网格、增强处理完成！")
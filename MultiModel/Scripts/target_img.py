import cv2
import os

# 图像路径与输出目录
input_path = 'data/train/0.png'
output_dir = 'output_manual_select'
os.makedirs(output_dir, exist_ok=True)

# 导联名称顺序
lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# 读取图像（原图）
img_full = cv2.imread(input_path)
h_full, w_full = img_full.shape[:2]

# 设置缩放比例，例如 0.5（你也可以尝试改为 0.4 或 0.6）
scale = 0.5
w_disp, h_disp = int(w_full * scale), int(h_full * scale)
img_disp = cv2.resize(img_full, (w_disp, h_disp))

# 状态变量
rois = {}
ix, iy = -1, -1
drawing = False
current_lead = 0


def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, img_disp, current_lead

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        img_temp = img_disp.copy()
        cv2.rectangle(img_temp, (ix, iy), (x, y), (0, 255, 0), 2)
        cv2.imshow("Select ECG Lead (Scaled)", img_temp)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.rectangle(img_disp, (ix, iy), (x, y), (0, 255, 0), 2)

        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)

        # 映射回原图坐标
        orig_x1 = int(x1 / scale)
        orig_y1 = int(y1 / scale)
        orig_x2 = int(x2 / scale)
        orig_y2 = int(y2 / scale)

        rois[lead_names[current_lead]] = [orig_y1, orig_y2, orig_x1, orig_x2]
        print(f"[{lead_names[current_lead]}] 坐标 (原图): [top={orig_y1}, bottom={orig_y2}, left={orig_x1}, right={orig_x2}]")


cv2.namedWindow("Select ECG Lead (Scaled)")
cv2.setMouseCallback("Select ECG Lead (Scaled)", draw_rectangle)

print("🖱 请在缩放图像中用鼠标框选每个导联区域，按 S 保存，ESC 退出")

while current_lead < len(lead_names):
    img_disp = cv2.resize(img_full, (w_disp, h_disp))
    cv2.putText(img_disp, f"Select lead: {lead_names[current_lead]}", (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Select ECG Lead (Scaled)", img_disp)
    key = cv2.waitKey(0)

    if key == ord('s'):
        # 保存对应区域图像
        y1, y2, x1, x2 = rois[lead_names[current_lead]]
        roi_img = img_full[y1:y2, x1:x2]
        cv2.imwrite(os.path.join(output_dir, f"{lead_names[current_lead]}.png"), roi_img)
        current_lead += 1

    elif key == 27:  # ESC
        print("🚪 手动中止")
        break

cv2.destroyAllWindows()

# 输出全部坐标
print("\n✅ 所有导联坐标：")
for lead, coords in rois.items():
    print(f"    '{lead}': {coords},")
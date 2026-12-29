import os
import cv2
import numpy as np
import re
import logging
import json
from pathlib import Path
from tqdm import tqdm
from paddleocr import PaddleOCR
import argparse

# PaddleOCR settings
OCR_LANG = 'ch'
OCR_DET_LIMIT_SIDE_LEN = 1280
OCR_DET_DB_THRESH = 0.2
OCR_DET_DB_BOX_THRESH = 0.5
OCR_DET_DB_UNCLIP_RATIO = 2.2

# Horizontal merge (same line)
MERGE_H_X_THRESH_RATIO = 2.5
MERGE_H_Y_IOU_THRESH = 0.4
MERGE_H_COLOR_THRESH = 100
MERGE_H_ANGLE_THRESH = 10

# Vertical merge (same paragraph)
MERGE_V_Y_THRESH_RATIO = 1.0
MERGE_V_HEIGHT_THRESH = 0.8
MERGE_V_COLOR_THRESH = 50
MERGE_V_ALIGN_THRESH = 20
MERGE_V_ANGLE_THRESH = 10

# Cropping & alpha filtering
PADDING = 2
CLEAN_EDGE_THRESHOLD = 180
CLEAN_EDGE_KERNEL_SIZE = 1
FINAL_CROP_THRESHOLD = 210
FINAL_CROP_KERNEL_SIZE = 3

FINAL_LAYER_COLOR_THRESH = 60
FINAL_LAYER_MIN_ALPHA = 10
GRAY_TEXT_S_THRESH = 70

COMPLICATED_MASK = True  # stroke-level mask instead of rectangular bbox mask
COMPLICATED_DILATE_PX = 5

RAW_MASK_PADDING_PX = 2
RAW_MASK_DILATE_PX = 2
RAW_MASK_BLUR_KSIZE = 0

logging.getLogger("ppocr").setLevel(logging.WARNING)


def imread_unicode(path):
    stream = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(stream, cv2.IMREAD_UNCHANGED)

def imwrite_unicode(path, img):
    cv2.imencode('.png', img)[1].tofile(path)

def preprocess_for_detection(img_rgba, bg_color='black'):
    if img_rgba is None: return None
    if len(img_rgba.shape) == 2: return cv2.cvtColor(img_rgba, cv2.COLOR_GRAY2BGR)
    if img_rgba.shape[2] == 3: return img_rgba
    b, g, r, a = cv2.split(img_rgba)
    foreground = cv2.merge((b, g, r))
    alpha_mask = a.astype(float) / 255.0
    alpha_mask = np.stack([alpha_mask] * 3, axis=-1)
    background = np.zeros_like(foreground, dtype=float) if bg_color == 'black' else np.ones_like(foreground, dtype=float) * 255.0
    blended = (foreground.astype(float) * alpha_mask) + (background * (1.0 - alpha_mask))
    return blended.astype(np.uint8)

def hsv_color_distance_map(hsv_img, ref_hsv):
    h = hsv_img[..., 0].astype(np.float32)
    s = hsv_img[..., 1].astype(np.float32)
    v = hsv_img[..., 2].astype(np.float32)
    h2, s2, v2 = map(float, ref_hsv)
    dh = np.abs(h - h2)
    dh = np.minimum(dh, 180.0 - dh) * 2.0
    ds = np.abs(s - s2)
    dv = np.abs(v - v2)
    return np.sqrt(dh * dh + ds * ds + (dv * 0.8) * (dv * 0.8))

def color_distance(hsv1, hsv2):
    h1, s1, v1 = hsv1
    h2, s2, v2 = hsv2
    h_diff = min(abs(h1 - h2), 180 - abs(h1 - h2)) * 2
    return np.sqrt(h_diff**2 + abs(s1 - s2)**2 + (abs(v1 - v2) * 0.8)**2)

def get_local_text_mask(bbox, img_original):
    h_img, w_img = img_original.shape[:2]
    x_min, x_max = max(0, int(bbox.x_min) - PADDING), min(w_img, int(bbox.x_max) + PADDING)
    y_min, y_max = max(0, int(bbox.y_min) - PADDING), min(h_img, int(bbox.y_max) + PADDING)
    if x_max <= x_min or y_max <= y_min: return None, (0,0,0,0)

    crop_img = img_original[y_min:y_max, x_min:x_max]
    bgr = crop_img[:, :, :3] if crop_img.shape[2] == 4 else crop_img
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge_mean = np.mean(np.concatenate([mask_bin[0, :], mask_bin[-1, :], mask_bin[:, 0], mask_bin[:, -1]]))
    text_mask = cv2.bitwise_not(mask_bin) if edge_mean > 127 else mask_bin

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if bbox.color == (0, 0, 0):
        color_mask = np.ones_like(text_mask, dtype=np.uint8) * 255
    else:
        h2, s2, v2 = bbox.color
        S, V = hsv[..., 1], hsv[..., 2]
        if s2 < 40:
            s_thresh = GRAY_TEXT_S_THRESH
            v_thresh = max(200, int(v2) - 25) if v2 > 180 else min(90, int(v2) + 25)
            color_mask = ((S < s_thresh) & (V > v_thresh)).astype(np.uint8) * 255 if v2 > 180 else ((S < s_thresh) & (V < v_thresh)).astype(np.uint8) * 255
        else:
            dist_map = hsv_color_distance_map(hsv, bbox.color)
            color_mask = (dist_map < FINAL_LAYER_COLOR_THRESH).astype(np.uint8) * 255
    
    final_mask = cv2.bitwise_and(text_mask, color_mask)
    return final_mask, (x_min, y_min, x_max, y_max)

def make_raw_bbox_mask(img_shape, bboxes, img_original=None, complicated=False, padding_px=0, dilate_px=0, invert=False, blur_ksize=0):
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if complicated and img_original is not None:
        for bbox in bboxes:
            local_m, (x1, y1, x2, y2) = get_local_text_mask(bbox, img_original)
            if local_m is not None:
                mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], local_m)
        total_dilate = COMPLICATED_DILATE_PX
    else:
        for bbox in bboxes:
            pts = bbox.corners.astype(np.int32)
            cv2.fillPoly(mask, [pts], 255)
        total_dilate = int(max(0, padding_px) + max(0, dilate_px))

    if total_dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (total_dilate * 2 + 1, total_dilate * 2 + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    if blur_ksize >= 3 and blur_ksize % 2 == 1:
        mask = cv2.GaussianBlur(mask, (blur_ksize, blur_ksize), 0)

    if invert: mask = cv2.bitwise_not(mask)
    return mask

# ==========================================
# 2. TextBBox 類別
# ==========================================
class TextBBox:
    def __init__(self, raw_points, text, score, image_source=None):
        self.raw_points = np.array(raw_points, dtype=np.float32)
        self.text, self.score = text, score
        self.color = (0, 0, 0)
        self.x_min, self.x_max = np.min(self.raw_points[:, 0]), np.max(self.raw_points[:, 0])
        self.y_min, self.y_max = np.min(self.raw_points[:, 1]), np.max(self.raw_points[:, 1])
        self.w_aabb, self.h_aabb = self.x_max - self.x_min, self.y_max - self.y_min
        self.cx, self.cy = (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2
        rect = cv2.minAreaRect(self.raw_points)
        (self.rot_cx, self.rot_cy), (w, h), self.angle = rect
        if self.w_aabb > self.h_aabb * 1.2: self.angle = 0.0
        self.corners = np.int0(cv2.boxPoints(rect))
        if image_source is not None: self._extract_main_color(image_source)

    def _extract_main_color(self, image_source):
        mask_geo = np.zeros(image_source.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_geo, [self.corners], 255)
        x, y, w, h = cv2.boundingRect(self.corners)
        x, y = max(0, x), max(0, y)
        roi = image_source[y:y+h, x:x+w]
        if roi.size == 0: return
        roi_bgr = roi[:, :, :3] if roi.shape[2] == 4 else roi
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        _, m_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_mask = cv2.bitwise_and(cv2.bitwise_not(m_bin) if np.mean(np.concatenate([m_bin[0,:], m_bin[-1,:], m_bin[:,0], m_bin[:,-1]])) > 127 else m_bin, mask_geo[y:y+h, x:x+w])
        pixels = roi_bgr[t_mask == 255]
        if pixels.shape[0] > 0:
            self.color = tuple(map(int, np.median(cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)))

    @property
    def is_vertical(self): return self.h_aabb > (self.w_aabb * 0.9)

    @staticmethod
    def from_group(group_list):
        if not group_list: return None
        if len(group_list) == 1: return group_list[0]
        pts = np.array([p for b in group_list for p in b.raw_points])
        x1, y1 = np.min(pts, axis=0); x2, y2 = np.max(pts, axis=0)
        sorted_bboxes = sorted(group_list, key=lambda b: b.cx) if (max(b.cx for b in group_list) - min(b.cx for b in group_list)) > (max(b.cy for b in group_list) - min(b.cy for b in group_list)) else sorted(group_list, key=lambda b: b.cy)
        new_bbox = TextBBox([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], " ".join([b.text for b in sorted_bboxes]), sum(b.score for b in group_list)/len(group_list))
        new_bbox.color, new_bbox.angle = group_list[0].color, group_list[0].angle
        return new_bbox

def merge_horizontal_boxes(bbox_list, x_thresh_ratio, y_iou_thresh, color_thresh, angle_thresh):
    if not bbox_list: return []
    bbox_list_by_y = sorted(bbox_list, key=lambda b: b.y_min)
    rows, current_row = [], [bbox_list_by_y[0]]
    for i in range(1, len(bbox_list_by_y)):
        cand, ref = bbox_list_by_y[i], current_row[-1]
        if (max(0, min(ref.y_max, cand.y_max) - max(ref.y_min, cand.y_min)) / (min(ref.h_aabb, cand.h_aabb) + 1e-5)) > y_iou_thresh: current_row.append(cand)
        else: rows.append(current_row); current_row = [cand]
    if current_row: rows.append(current_row)
    final_res = []
    for row in rows:
        row = sorted(row, key=lambda b: b.x_min); pending = [row[0]]
        for i in range(1, len(row)):
            cand, ref = row[i], pending[-1]
            if (max(0, min(ref.y_max, cand.y_max) - max(ref.y_min, cand.y_min)) / (min(ref.h_aabb, cand.h_aabb) + 1e-5)) > y_iou_thresh and (cand.x_min - ref.x_max) < (max(ref.w_aabb, cand.w_aabb) * (6.0 if ref.is_vertical and cand.is_vertical else x_thresh_ratio)) and color_distance(ref.color, cand.color) < color_thresh and abs(ref.angle - cand.angle) < angle_thresh: pending.append(cand)
            else: final_res.append(TextBBox.from_group(pending)); pending = [cand]
        if pending: final_res.append(TextBBox.from_group(pending))
    return final_res

def group_by_columns(bbox_list):
    if not bbox_list: return []
    bbox_list = sorted(bbox_list, key=lambda b: b.x_min)
    columns, current_col, col_x_max = [], [bbox_list[0]], bbox_list[0].x_max
    for i in range(1, len(bbox_list)):
        if bbox_list[i].x_min < (col_x_max + 50): current_col.append(bbox_list[i]); col_x_max = max(col_x_max, bbox_list[i].x_max)
        else: columns.append(current_col); current_col = [bbox_list[i]]; col_x_max = bbox_list[i].x_max
    if current_col: columns.append(current_col)
    return columns

def merge_vertical_boxes(bbox_list, y_thresh_ratio, height_thresh, color_thresh, align_thresh, angle_thresh):
    if not bbox_list: return []
    bbox_list = sorted(bbox_list, key=lambda b: b.y_min); final_res, pending = [], [bbox_list[0]]
    for i in range(1, len(bbox_list)):
        cand, ref = bbox_list[i], pending[-1]
        is_aligned = any(abs(getattr(ref, a) - getattr(cand, a)) < align_thresh for a in ['x_min', 'x_max', 'cx'])
        if (cand.y_min - ref.y_max) < (min(ref.h_aabb, cand.h_aabb) * (y_thresh_ratio + (1.5 if abs(ref.x_min - cand.x_min) < 5 else 0))) and is_aligned and (min(ref.h_aabb, cand.h_aabb) / (max(ref.h_aabb, cand.h_aabb) + 1e-5) > height_thresh or is_aligned) and color_distance(ref.color, cand.color) < color_thresh and abs(ref.angle - cand.angle) < angle_thresh: pending.append(cand)
        else: final_res.append(TextBBox.from_group(pending)); pending = [cand]
    if pending: final_res.append(TextBBox.from_group(pending))
    return final_res

def process_final_layer(bbox, img_original, ocr_engine):
    local_mask, (x1, y1, x2, y2) = get_local_text_mask(bbox, img_original)
    if local_mask is None:
        return None

    alpha = cv2.GaussianBlur(local_mask, (3, 3), 0)
    alpha[alpha < FINAL_LAYER_MIN_ALPHA] = 0
    bgr = img_original[y1:y2, x1:x2][:, :, :3] if img_original.shape[2] == 4 else img_original[y1:y2, x1:x2]
    return cv2.merge([*cv2.split(bgr), alpha])

def get_processing_tasks(input_path):
    p = Path(input_path)
    if not p.exists(): return []
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tiff'}
    tasks = [(f.stem, f) for f in (p.iterdir() if p.is_dir() else [p]) if f.suffix.lower() in exts]
    return sorted(tasks, key=lambda x: x[0])

print("正在初始化 PaddleOCR 模型...")
ocr_engine = PaddleOCR(use_angle_cls=True, lang=OCR_LANG, show_log=False, det_limit_side_len=OCR_DET_LIMIT_SIDE_LEN, det_db_thresh=OCR_DET_DB_THRESH, det_db_box_thresh=OCR_DET_DB_BOX_THRESH, det_db_unclip_ratio=OCR_DET_DB_UNCLIP_RATIO)

def main(input_path, output_dir):
    tasks = get_processing_tasks(input_path)
    if not tasks: return
    os.makedirs(output_dir, exist_ok=True)
    for task_name, img_path in tqdm(tasks):
        img_original = imread_unicode(str(img_path))
        if img_original is None: continue
        result = ocr_engine.ocr(preprocess_for_detection(img_original), cls=True)
        save_folder = os.path.join(output_dir, task_name)
        os.makedirs(save_folder, exist_ok=True)
        
        if result and result[0]:
            all_bboxes = [TextBBox(item[0], item[1][0], item[1][1], img_original) for item in result[0]]
            
            # --- [ 1. 輸出 Raw 視覺化圖 (框框顏色 = 偵測出的文字顏色) ] ---
            img_vis_raw = img_original.copy()
            for bbox in all_bboxes:
                # 將 bbox.color (HSV) 轉為 OpenCV 繪圖用的 BGR 格式
                hsv_px = np.uint8([[[bbox.color[0], bbox.color[1], bbox.color[2]]]])
                bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)[0][0]
                # 確保顏色數值是原生 Python int，避免 OpenCV 報錯
                draw_color = (int(bgr_px[0]), int(bgr_px[1]), int(bgr_px[2]))
                
                cv2.polylines(img_vis_raw, [bbox.corners], True, draw_color, 2)
            imwrite_unicode(os.path.join(save_folder, "result_raw.png"), img_vis_raw)
            
            # --- [ 遮罩輸出 ] ---
            m_normal = make_raw_bbox_mask(img_original.shape, all_bboxes, img_original, complicated=COMPLICATED_MASK, padding_px=RAW_MASK_PADDING_PX, dilate_px=RAW_MASK_DILATE_PX, invert=False, blur_ksize=RAW_MASK_BLUR_KSIZE)
            m_inv = make_raw_bbox_mask(img_original.shape, all_bboxes, img_original, complicated=COMPLICATED_MASK, padding_px=RAW_MASK_PADDING_PX, dilate_px=RAW_MASK_DILATE_PX, invert=True, blur_ksize=RAW_MASK_BLUR_KSIZE)
            imwrite_unicode(os.path.join(save_folder, "raw_bbox_mask.png"), m_normal)
            imwrite_unicode(os.path.join(save_folder, "raw_bbox_mask_inv.png"), m_inv)

            # --- [ 合併邏輯 ] ---
            merged_h = merge_horizontal_boxes(all_bboxes, MERGE_H_X_THRESH_RATIO, MERGE_H_Y_IOU_THRESH, MERGE_H_COLOR_THRESH, MERGE_H_ANGLE_THRESH)
            final_bboxes = []
            for col in group_by_columns(merged_h): 
                final_bboxes.extend(merge_vertical_boxes(col, MERGE_V_Y_THRESH_RATIO, MERGE_V_HEIGHT_THRESH, MERGE_V_COLOR_THRESH, MERGE_V_ALIGN_THRESH, MERGE_V_ANGLE_THRESH))
            
            # --- [ 2. 輸出合併後視覺化圖 ] ---
            img_vis_merged = img_original.copy()
            for bbox in final_bboxes:
                cv2.polylines(img_vis_merged, [bbox.corners], True, (0, 255, 0), 2) # 合併框維持綠色
            imwrite_unicode(os.path.join(save_folder, "result_merged.png"), img_vis_merged)
            
            # --- [ JSON 與 Layer 輸出 ] ---
            raw_info = []
            for i, bbox in enumerate(all_bboxes):
                raw_info.append({"id": i, "text": bbox.text, "score": float(bbox.score), "position": {"x_min": int(bbox.x_min), "y_min": int(bbox.y_min), "x_max": int(bbox.x_max), "y_max": int(bbox.y_max)}, "color_hsv": list(bbox.color)})
            with open(os.path.join(save_folder, "bbox_raw.json"), 'w', encoding='utf-8') as f: json.dump(raw_info, f, ensure_ascii=False, indent=4)

            merged_info = []
            for i, bbox in enumerate(final_bboxes):
                layer_img = process_final_layer(bbox, img_original, ocr_engine)
                safe_text = re.sub(r'[\\/*?:"<>|]', "", bbox.text)[:30] or f"unknown_{i}"
                fname = f"layer_{i:02d}_{safe_text}.png"
                if layer_img is not None: imwrite_unicode(os.path.join(save_folder, fname), layer_img)
                merged_info.append({"id": i, "text": bbox.text, "filename": fname, "position": {"x_min": int(bbox.x_min), "y_min": int(bbox.y_min), "x_max": int(bbox.x_max), "y_max": int(bbox.y_max)}})
            with open(os.path.join(save_folder, "bbox_info.json"), 'w', encoding='utf-8') as f: json.dump(merged_info, f, ensure_ascii=False, indent=4)

    print("全部處理完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR Text Detection and Extraction Tool")
    
    # 設定參數
    parser.add_argument('--input_dir', type=str, required=True, 
                        help='Path to the input directory containing images (e.g., ../inputs)')
    parser.add_argument('--output_dir', type=str, required=True, 
                        help='Path to the output root directory (e.g., ../ab_text_result)')

    args = parser.parse_args()

    # 傳入參數執行
    main(args.input_dir, args.output_dir)
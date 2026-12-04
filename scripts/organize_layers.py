import os
import shutil
import json
import logging
from pathlib import Path
from PIL import Image  # 必須安裝: pip install Pillow
import argparse
# --- 設定路徑 ---

PADDING = 2  # 必須與 text_process.py 中的 PADDING 預設值一致

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def organize_piccollage_layers(text_dir, other_dir, output_dir):
    # 建立輸出的根目錄
    output_path = Path(output_dir)
    ensure_dir(output_path)

    if not os.path.exists(text_dir):
        print(f"錯誤：找不到目錄 {text_dir}")
        return

    # 取得所有的資料夾名稱 (假設 Result 和 Result2 的資料夾結構一致，資料夾名稱即為 ID，如 piccollage_001)
    image_folders = sorted([f for f in os.listdir(text_dir) if os.path.isdir(os.path.join(text_dir, f))])

    print(f"開始處理 {len(image_folders)} 個專案，輸出模式：扁平化 (ID_LayerIdx.png)...")

    for folder_name in image_folders:
        current_layer_idx = 0
        
        # 設定來源路徑
        text_folder_path = Path(text_dir) / folder_name
        other_folder_path = Path(other_dir) / folder_name
        
        # 1. 取得畫布尺寸 (Canvas Size)
        # 為了把文字貼回去，我們需要知道原始畫布多大
        canvas_size = None
        bg_file = other_folder_path / "background.png"
        
        # 先嘗試從背景圖讀取尺寸
        if bg_file.exists():
            with Image.open(bg_file) as img:
                canvas_size = img.size # (width, height)
        else:
            # 如果沒有背景圖，嘗試找前景圖來讀取尺寸
            try:
                fg_files = list(other_folder_path.glob("foreground_*.png"))
                if fg_files:
                    with Image.open(fg_files[0]) as img:
                        canvas_size = img.size
            except Exception:
                pass
        
        if canvas_size is None:
            print(f"[警告] 跳過 {folder_name}: 無法決定畫布尺寸 (找不到 background 或 foreground)")
            continue

        # ==========================================
        # 處理順序：由下到上 (Bottom -> Top)
        # 順序：背景 -> 前景 -> 文字
        # 命名格式：{folder_name}_{current_layer_idx}.png
        # ==========================================

        # --- 2. 處理背景層 (Bottom) ---
        if bg_file.exists():
            new_name = f"{folder_name}_{current_layer_idx}.png"
            shutil.copy(bg_file, output_path / new_name)
            current_layer_idx += 1

        # --- 3. 處理前景層 (Middle) ---
        if other_folder_path.exists():
            # 確保前景層依照檔名排序 (例如 foreground_00, foreground_01...)
            foreground_files = sorted([
                f for f in other_folder_path.glob("foreground_*.png")
                if f.name.startswith("foreground_")
            ])
            for f in foreground_files:
                new_name = f"{folder_name}_{current_layer_idx}.png"
                shutil.copy(f, output_path / new_name)
                current_layer_idx += 1

        # --- 4. 處理文字層 (Top) - 貼回全尺寸畫布 ---
        json_path = text_folder_path / "bbox_info.json"
        
        if text_folder_path.exists() and json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as jf:
                    bbox_data = json.load(jf)
                
                # 建立 filename 到 bbox 資訊的查找表，確保我們用的座標是對應到正確的圖
                bbox_map = {item['filename']: item for item in bbox_data}

                # 讀取文字裁切圖
                text_files = sorted([
                    f for f in text_folder_path.glob("layer_*.png") 
                    if f.name.startswith("layer_")
                ])

                for f in text_files:
                    if f.name not in bbox_map:
                        print(f"  [跳過] {f.name} (在 JSON 中找不到對應資訊)")
                        continue
                    
                    # 讀取裁切的小圖
                    crop_img = Image.open(f).convert("RGBA")
                    
                    # 讀取位置資訊
                    pos_info = bbox_map[f.name]['position']
                    
                    # 計算貼上的座標 (需扣除 text_process.py 增加的 Padding)
                    paste_x = max(0, int(pos_info['x_min']) - PADDING)
                    paste_y = max(0, int(pos_info['y_min']) - PADDING)
                    
                    # 創建全尺寸透明畫布
                    full_layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
                    
                    # 貼上裁切圖
                    full_layer.paste(crop_img, (paste_x, paste_y))
                    
                    # 儲存到根目錄，命名格式：ID_Layer.png
                    new_name = f"{folder_name}_{current_layer_idx}.png"
                    full_layer.save(output_path / new_name)
                    
                    current_layer_idx += 1
                    
            except Exception as e:
                print(f"[錯誤] 處理 {folder_name} 的文字層時發生異常: {e}")

    print(f"\n整理完成！所有檔案已存於: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DLCV Final Project: Merge Text and Background/Foreground Layers")
    
    # 設定參數
    parser.add_argument('--text_dir', type=str, required=True, 
                        help='Path to the directory containing text layer crops and JSON (e.g., ./ab_text_result)')
    parser.add_argument('--other_dir', type=str, required=True, 
                        help='Path to the directory containing background and foreground layers (e.g., ./Result2)')
    parser.add_argument('--output_dir', type=str, required=True, 
                        help='Path to the output directory (e.g., ./outputs)')

    args = parser.parse_args()

    # 執行主程式
    organize_piccollage_layers(args.text_dir, args.other_dir, args.output_dir)
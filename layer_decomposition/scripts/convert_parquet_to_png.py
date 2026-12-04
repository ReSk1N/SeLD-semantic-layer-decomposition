import os
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

# 設定資料集路徑
DATASET_PATH = "./DLCV2025_final_project_piccollage"
OUTPUT_DIR = "./dataset_images"

def save_images(split_name):
    print(f"📥 正在載入 {split_name} 資料集...")
    try:
        ds = load_dataset(DATASET_PATH, split=split_name)
    except Exception as e:
        print(f"⚠️ 讀取 {split_name} 失敗 (可能是沒有這個 split)，跳過。")
        return

    # 建立輸出目錄
    save_path = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(save_path, exist_ok=True)
    
    print(f"🔨 正在處理 {split_name} ...")
    
    # --- 關鍵：自動偵測圖片欄位名稱 ---
    first_item = ds[0]
    target_key = None
    
    # 優先檢查 'image' 且必須是單張圖片 (不是 list)
    if 'image' in first_item and isinstance(first_item['image'], Image.Image):
        target_key = 'image'
    # 如果 'image' 是 list (代表是圖層)，則改找 'preview'
    elif 'preview' in first_item and isinstance(first_item['preview'], Image.Image):
        target_key = 'preview'
        print(f"ℹ️ 偵測到 'image' 欄位是圖層列表，改使用 'preview' 作為輸入圖片。")
    
    if target_key is None:
        print("❌ 錯誤：找不到合適的圖片欄位 (既不是 'image' 也不是 'preview')")
        print(f"   目前的欄位有: {list(first_item.keys())}")
        return

    print(f"✅ 使用 '{target_key}' 欄位作為輸入圖片。")

    # --- 開始轉檔 ---
    for i, item in enumerate(tqdm(ds)):
        img = item[target_key] # 讀取圖片
        
        # 取得檔名 (優先使用 id)
        if 'id' in item:
            file_name = item['id']
        else:
            file_name = f"{i:05d}"
            
        file_name = str(file_name).replace('.png', '') # 去除副檔名避免重複
        
        # 存檔
        img.save(os.path.join(save_path, f"{file_name}.png"))

if __name__ == "__main__":
    # 根據你的 Dataset info，目前只有 train split
    # 但如果之後有 validation 或 test，這裡也可以加進去
    for split in ["train", "validation", "test"]:
        save_images(split)
        
    print(f"\n🎉 所有圖片已解壓縮至: {os.path.abspath(OUTPUT_DIR)}")
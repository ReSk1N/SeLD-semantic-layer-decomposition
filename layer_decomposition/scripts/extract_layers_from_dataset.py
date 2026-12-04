import os
from datasets import load_dataset
from PIL import Image
import json

def extract_specific_image_layers(target_id):
    # 1. 設定
    DATASET_PATH = "WalkerHsu/DLCV2025_final_project_piccollage"
    
    # 移除 .png 副檔名 (如果有的話)，因為 dataset id 通常不含副檔名
    clean_id = target_id.replace(".png", "").replace(".jpg", "")
    OUTPUT_DIR = f"./output_{clean_id}"
    
    print(f"🚀 正在連接 Hugging Face 資料集: {DATASET_PATH}")
    print(f"🔍 正在搜尋 ID: {clean_id} (這可能需要一點時間)...")

    # 2. 使用 Streaming 模式讀取 (不下載全量數據)
    ds = load_dataset(DATASET_PATH, split="train", streaming=True)
    
    found_item = None
    
    # 3. 遍歷搜尋
    # 注意：如果運氣不好該 ID 在很後面，可能會跑比較久
    for i, item in enumerate(ds):
        # 轉成字串比對比較保險
        if str(item['id']) == clean_id:
            found_item = item
            break
        
        # 顯示進度讓你知道程式還活著
        if i % 1000 == 0:
            print(f"   已掃描 {i} 筆資料...", end="\r")

    if found_item is None:
        print(f"\n❌ 錯誤：找不到 ID 為 {clean_id} 的圖片！")
        return

    print(f"\n✅ 找到了！ ID: {clean_id}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 4. 儲存合成預覽圖 (Preview)
    if found_item.get('preview'):
        preview_path = os.path.join(OUTPUT_DIR, "00_composite_preview.png")
        found_item['preview'].save(preview_path)
        print(f"💾 已儲存預覽圖: {preview_path}")

    # 5. 取得圖層與 metadata
    layers = found_item.get('image', [])
    lefts = found_item.get('left', [])
    tops = found_item.get('top', [])
    widths = found_item.get('width', [])
    heights = found_item.get('height', [])
    angles = found_item.get('angle', [])
    
    # 6. 儲存所有圖層
    print(f"📚 發現 {len(layers)} 個圖層，開始儲存...")
    
    metadata_log = []
    
    for i, layer in enumerate(layers):
        # 檔名包含索引
        filename = f"layer_{i:02d}.png"
        save_path = os.path.join(OUTPUT_DIR, filename)
        
        # 儲存圖片 (保留 RGBA 透明度)
        layer.save(save_path, "PNG")
        
        # 收集資訊
        w, h = layer.size
        # 防呆：確認 metadata 列表長度足夠
        l_pos = lefts[i] if i < len(lefts) else "N/A"
        t_pos = tops[i] if i < len(tops) else "N/A"
        rot = angles[i] if i < len(angles) else 0
        
        info = f"Layer {i:02d}: {w}x{h} | Pos({l_pos}, {t_pos}) | Rot: {rot}°"
        print(f"   -> {info}")
        metadata_log.append(info)

    # 7. 儲存佈局資訊文件 (方便你對照)
    with open(os.path.join(OUTPUT_DIR, "layout_info.txt"), "w") as f:
        f.write(f"ID: {clean_id}\n")
        f.write(f"Canvas: {found_item.get('canvas_width')} x {found_item.get('canvas_height')}\n")
        f.write("-" * 30 + "\n")
        f.write("\n".join(metadata_log))

    print(f"\n🎉 全部完成！請查看資料夾: {OUTPUT_DIR}")

if __name__ == "__main__":
    # 在這裡輸入你要抓的 ID
    TARGET_ID = "5888a29a95a7a863ddcc1c96" 
    extract_specific_image_layers(TARGET_ID)
import os
import argparse
from pathlib import Path
from PIL import Image
from semantic_layerd_pro import SemanticLayerD

# 支援的圖片副檔名
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}

def find_all_image_tasks(input_dir: Path):
    """
    掃描 input_dir 下的所有圖片檔案
    回傳: [(task_name, image_path), ...]
    task_name 會使用圖片的檔名 (不含副檔名)
    """
    tasks = []
    if not input_dir.exists():
        return tasks

    # 取得資料夾下所有檔案並排序
    for p in sorted(input_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            tasks.append((p.stem, p)) # p.stem 是檔名，例如 "cat_01"

    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Input folder containing images")
    parser.add_argument("--weights", type=str, required=True, help="Path to your model_last.pth (or safetensors)")
    parser.add_argument("--output", type=str, default="./results", help="Output root directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device: cuda/cpu")
    parser.add_argument("--max_iterations", type=int, default=12, help="decompose max_iterations")
    parser.add_argument("--debug", action="store_true", help="Save intermediate artifacts into <out>/debug")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    # 初始化模型
    print(f"Initializing Semantic LayerD on {args.device}...")
    layerd = SemanticLayerD(matting_weight_path=args.weights, device=args.device)

    # 尋找所有圖片任務
    tasks = find_all_image_tasks(input_path)
    if not tasks:
        print(f"No images found in {input_path}. Supported extensions: {IMG_EXTS}")
        return

    print(f"Found {len(tasks)} images. Start processing...")

    for task_name, img_path in tasks:
        try:
            print(f"\n====================[Processing] {img_path.name}====================")

            # 為每張圖片建立獨立的輸出資料夾
            out_dir = output_root / task_name
            out_dir.mkdir(parents=True, exist_ok=True)

            # --- 新增：定義 Inpainting 儲存路徑 ---
            inp_dir = out_dir / "inpainting"
            # ------------------------------------

            # 載入圖片
            img = Image.open(img_path).convert("RGB")

            # 儲存原圖備查
            img.save(out_dir / "original.png")

            # Debug 設定
            debug_dir = None
            if args.debug:
                debug_dir = str(out_dir / "debug")

            # 執行分解
            layers = layerd.decompose(
                img,
                inpainting_dir=inp_dir, # <-- 傳入 inpainting_dir
                max_iterations=args.max_iterations,
                debug_dir=debug_dir,
                debug_base_tag=task_name,
            )

            # 儲存結果
            if not layers:
                print(f"[INFO] {task_name}: no layers found, saving original as background")
                img.save(out_dir / "background.png")
            elif len(layers) == 1:
                print(f"[INFO] {task_name}: only background detected")
                layers[0].save(out_dir / "background.png")
            else:
                print(f"[INFO] {task_name}: background + {len(layers) - 1} foreground layers")
                for i, layer in enumerate(layers):
                    filename = "background.png" if i == 0 else f"foreground_{i:02d}.png"
                    layer.save(out_dir / filename)

        except Exception as e:
            print(f"[ERROR] Failed to process {img_path.name}: {e}")

    print("\nAll images processed. Results saved to:", output_root.resolve())


if __name__ == "__main__":
    main()

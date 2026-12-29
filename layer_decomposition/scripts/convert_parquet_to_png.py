import os
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

DATASET_PATH = "./DLCV2025_final_project_piccollage"
OUTPUT_DIR = "./dataset_images"


def save_images(split_name):
    print(f"Loading split '{split_name}'...")
    try:
        ds = load_dataset(DATASET_PATH, split=split_name)
    except Exception:
        print(f"Split '{split_name}' not found, skipping.")
        return

    save_path = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(save_path, exist_ok=True)

    first_item = ds[0]
    target_key = None
    if "image" in first_item and isinstance(first_item["image"], Image.Image):
        target_key = "image"
    elif "preview" in first_item and isinstance(first_item["preview"], Image.Image):
        target_key = "preview"
        print("Using 'preview' column ('image' holds layer list).")

    if target_key is None:
        print(f"No usable image column found. Available keys: {list(first_item.keys())}")
        return

    for i, item in enumerate(tqdm(ds, desc=split_name)):
        img = item[target_key]
        file_name = str(item.get("id", f"{i:05d}")).replace(".png", "")
        img.save(os.path.join(save_path, f"{file_name}.png"))


if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        save_images(split)
    print(f"Saved images to {os.path.abspath(OUTPUT_DIR)}")

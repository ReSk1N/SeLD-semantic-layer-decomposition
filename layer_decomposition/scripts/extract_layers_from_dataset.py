import os
from datasets import load_dataset


def extract_specific_image_layers(target_id):
    dataset_path = "WalkerHsu/DLCV2025_final_project_piccollage"
    clean_id = target_id.replace(".png", "").replace(".jpg", "")
    output_dir = f"./output_{clean_id}"

    print(f"Streaming {dataset_path}, searching for id={clean_id}...")
    ds = load_dataset(dataset_path, split="train", streaming=True)

    found_item = None
    for i, item in enumerate(ds):
        if str(item["id"]) == clean_id:
            found_item = item
            break
        if i % 1000 == 0:
            print(f"Scanned {i} samples...", end="\r")

    if found_item is None:
        print(f"\nID {clean_id} not found.")
        return

    print(f"\nFound {clean_id}")
    os.makedirs(output_dir, exist_ok=True)

    if found_item.get("preview"):
        found_item["preview"].save(os.path.join(output_dir, "00_composite_preview.png"))

    layers = found_item.get("image", [])
    lefts = found_item.get("left", [])
    tops = found_item.get("top", [])
    angles = found_item.get("angle", [])

    metadata_log = []
    for i, layer in enumerate(layers):
        layer.save(os.path.join(output_dir, f"layer_{i:02d}.png"), "PNG")
        w, h = layer.size
        l_pos = lefts[i] if i < len(lefts) else "N/A"
        t_pos = tops[i] if i < len(tops) else "N/A"
        rot = angles[i] if i < len(angles) else 0
        info = f"Layer {i:02d}: {w}x{h} | Pos({l_pos}, {t_pos}) | Rot: {rot} deg"
        print(f"  {info}")
        metadata_log.append(info)

    with open(os.path.join(output_dir, "layout_info.txt"), "w") as f:
        f.write(f"ID: {clean_id}\n")
        f.write(f"Canvas: {found_item.get('canvas_width')} x {found_item.get('canvas_height')}\n")
        f.write("-" * 30 + "\n")
        f.write("\n".join(metadata_log))

    print(f"Saved {len(layers)} layers to {output_dir}")


if __name__ == "__main__":
    extract_specific_image_layers("5888a29a95a7a863ddcc1c96")

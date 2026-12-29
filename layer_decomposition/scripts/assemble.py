import io
import pandas as pd
from PIL import Image


def assemble_no_text_image(row, target_size=(512, 512)):
    """Composite all non-text elements (type != 1) onto a white RGB canvas."""
    c_w = row.get("canvas_width", 1080)
    c_h = row.get("canvas_height", 1080)
    canvas = Image.new("RGBA", (int(c_w), int(c_h)), (255, 255, 255, 0))

    types = row["type"]
    images = row["image"]
    lefts = row["left"]
    tops = row["top"]
    widths = row["width"]
    heights = row["height"]
    angles = row["angle"]
    opacities = row["opacity"]

    for i in range(len(types)):
        if types[i] == 1:
            continue

        img_data = images[i]
        try:
            if isinstance(img_data, dict) and "bytes" in img_data:
                element_img = Image.open(io.BytesIO(img_data["bytes"])).convert("RGBA")
            elif isinstance(img_data, bytes):
                element_img = Image.open(io.BytesIO(img_data)).convert("RGBA")
            elif hasattr(img_data, "convert"):
                element_img = img_data.convert("RGBA")
            else:
                continue
        except Exception:
            continue

        target_w = int(widths[i])
        target_h = int(heights[i])
        if target_w <= 0 or target_h <= 0:
            continue

        element_img = element_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        if angles[i] != 0:
            element_img = element_img.rotate(-angles[i], expand=True, resample=Image.Resampling.BICUBIC)

        if opacities[i] < 1.0:
            alpha = element_img.split()[3].point(lambda p: int(p * opacities[i]))
            element_img.putalpha(alpha)

        canvas.alpha_composite(element_img, (int(lefts[i]), int(tops[i])))

    final_image = Image.new("RGB", canvas.size, (255, 255, 255))
    final_image.paste(canvas, mask=canvas.split()[3])
    return final_image.resize(target_size)


if __name__ == "__main__":
    parquet_file = "./DLCV2025_final_project_piccollage/data/train-00000-of-00031.parquet"
    df = pd.read_parquet(parquet_file)
    for idx in range(10):
        result_img = assemble_no_text_image(df.iloc[idx])
        result_img.save(f"./assembled_outputs/debug_sample_{idx}_no_text.png")

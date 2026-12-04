import pandas as pd
import numpy as np
from PIL import Image
import io

def assemble_no_text_image(row, target_size=(512, 512)):
    """
    Composites all elements EXCEPT Text (Type 1) onto a canvas.
    Handles different data formats (PIL objects vs Parquet dicts).
    """
    
    # 1. Get Canvas Dimensions
    # Use metadata if available, otherwise default to 1080x1080 or the prompt's input size
    c_w = row.get('canvas_width', 1080)
    c_h = row.get('canvas_height', 1080)
    
    # Create transparent canvas
    canvas = Image.new("RGBA", (int(c_w), int(c_h)), (255, 255, 255, 0))
    
    # 2. Extract Layer Data
    types = row['type']
    images = row['image'] # This is the list of element images
    lefts = row['left']
    tops = row['top']
    widths = row['width']
    heights = row['height']
    angles = row['angle']
    opacities = row['opacity']
    
    # 3. Iterate Layers (Bottom to Top)
    for i in range(len(types)):
        
        # --- SKIP TEXT ELEMENTS (Type 1) ---
        if types[i] == 1:
            continue
            
        # --- LOAD IMAGE ROBUSTLY ---
        img_data = images[i]
        element_img = None
        
        try:
            if isinstance(img_data, dict) and 'bytes' in img_data:
                # Case A: Raw Parquet (Dictionary with bytes)
                element_img = Image.open(io.BytesIO(img_data['bytes'])).convert("RGBA")
            elif isinstance(img_data, bytes):
                # Case B: Raw Bytes
                element_img = Image.open(io.BytesIO(img_data)).convert("RGBA")
            elif hasattr(img_data, 'convert'): 
                # Case C: It's already a PIL Image (from HuggingFace datasets)
                element_img = img_data.convert("RGBA")
            else:
                continue # Unknown format
        except Exception:
            continue # Skip corrupted images

        # --- RESIZE ---
        target_w = int(widths[i])
        target_h = int(heights[i])
        if target_w <= 0 or target_h <= 0: continue
        
        element_img = element_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        
        # --- ROTATE ---
        if angles[i] != 0:
            # expand=True keeps corners, but PicCollage coords are usually center-based or top-left.
            # Standard composition often needs careful coordinate math for rotation.
            # For simplicity, we rotate around center.
            element_img = element_img.rotate(-angles[i], expand=True, resample=Image.Resampling.BICUBIC)

        # --- OPACITY ---
        if opacities[i] < 1.0:
            alpha = element_img.split()[3]
            alpha = alpha.point(lambda p: int(p * opacities[i]))
            element_img.putalpha(alpha)
            
        # --- POSITIONING ---
        # The 'left' and 'top' in PicCollage usually refer to the center of the element.
        # However, in many rendering engines they are top-left.
        # Based on your data, let's assume Top-Left for compositing.
        # We assume coordinates are relative to the canvas.
        paste_x = int(lefts[i])
        paste_y = int(tops[i])
        
        # Composite onto canvas
        canvas.alpha_composite(element_img, (paste_x, paste_y))
        
    # 4. Final Processing
    # Convert to RGB (white background) and resize to model input size
    final_image = Image.new("RGB", canvas.size, (255, 255, 255))
    final_image.paste(canvas, mask=canvas.split()[3])
    
    return final_image.resize(target_size)

# --- DEBUGGING / USAGE ---
if __name__ == "__main__":
    # Point to one of your parquet files
    parquet_file = "./DLCV2025_final_project_piccollage/data/train-00000-of-00031.parquet" 
    
    try:
        print(f"Reading {parquet_file}...")
        df = pd.read_parquet(parquet_file)
        
        # Process first 5 samples
        for idx in range(10):
            row = df.iloc[idx]
            print(f"Processing sample {idx}...")
            
            result_img = assemble_no_text_image(row)
            result_img.save(f"./assembled_outputs/debug_sample_{idx}_no_text.png")
            print(f"Saved debug_sample_{idx}_no_text.png")
            
    except Exception as e:
        print(f"Error: {e}")
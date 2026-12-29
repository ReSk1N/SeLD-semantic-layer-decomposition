import argparse
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"]

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def find_original_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists(): return p
    for ext in IMG_EXTS:
        hits = list(images_dir.rglob(f"{stem}{ext}"))
        if hits: return hits[0]
    return None

def read_mask_gray(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    return m

def convert_image_to_bgr_png(img_path: Path, out_png: Path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None: raise FileNotFoundError(f"Cannot read image: {img_path}")
    if img.ndim == 2:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = (a.astype(np.float32) / 255.0)[..., None]
        fg = cv2.merge([b, g, r]).astype(np.float32)
        bg = np.ones_like(fg, dtype=np.float32) * 255.0
        img_bgr = (fg * alpha + bg * (1.0 - alpha)).astype(np.uint8)
    else:
        img_bgr = img[:, :, :3]
    cv2.imwrite(str(out_png), img_bgr)

def compose_final_mask(mask_path: Path, inv_mask_path: Path, out_path: Path, 
                       mode: str = "and_not", blur_ksize: int = 0, debug_out: Path | None = None):
    """
    修正後的 Mask 組合邏輯
    mode "and_not": mask (255) AND (NOT inv_mask (0->255))
    mode "only_mask": 直接使用 mask_path
    """
    mask = read_mask_gray(mask_path)
    
    if mode == "only_mask":
        final_mask = mask
    else:
        inv_mask = read_mask_gray(inv_mask_path)
        if inv_mask.shape != mask.shape:
            inv_mask = cv2.resize(inv_mask, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        if mode == "and_not":
            # 如果 inv_mask 的文字是 0，我們需要把它轉成 255 才能跟 mask 做交集
            final_mask = cv2.bitwise_and(mask, cv2.bitwise_not(inv_mask))
        else:
            # 原始邏輯 (容易導致全黑)
            final_mask = cv2.bitwise_and(mask, inv_mask)

    if blur_ksize >= 3 and blur_ksize % 2 == 1:
        final_mask = cv2.GaussianBlur(final_mask, (blur_ksize, blur_ksize), 0)
        _, final_mask = cv2.threshold(final_mask, 127, 255, cv2.THRESH_BINARY)

    cv2.imwrite(str(out_path), final_mask)

    if debug_out:
        # 建立視覺化比對圖
        m_v = mask
        i_v = cv2.bitwise_not(read_mask_gray(inv_mask_path)) if mode == "and_not" else read_mask_gray(inv_mask_path)
        vis = np.concatenate([m_v, i_v, final_mask], axis=1)
        cv2.imwrite(str(debug_out), vis)

    return float(np.count_nonzero(final_mask == 255)) / float(final_mask.size)

def run_iopaint_batch(work_img_dir: Path, work_mask_dir: Path, out_dir: Path, device: str):
    cmd = [
        "iopaint", "run",
        "--model=lama",
        f"--device={device}",
        f"--image={str(work_img_dir)}",
        f"--mask={str(work_mask_dir)}",
        f"--output={str(out_dir)}",
    ]
    print(f"Executing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--result_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--mask_mode", type=str, default="and_not", choices=["and", "and_not", "only_mask"])
    ap.add_argument("--debug_masks", action="store_true")
    args = ap.parse_args()

    # Ensure images_dir, result_dir, and working directories exist
    images_dir, result_dir, out_dir = Path(args.images_dir), Path(args.result_dir), Path(args.out_dir)
    work_root = Path("_lama_work")
    work_img_dir, work_mask_dir = work_root / "images", work_root / "masks"
    for d in [work_img_dir, work_mask_dir, out_dir]: d.mkdir(parents=True, exist_ok=True)

    subfolders = sorted([p for p in result_dir.iterdir() if p.is_dir()])
    prepared = 0

    for sf in subfolders:
        stem = sf.name
        img_path = find_original_image(images_dir, stem)
        mask_path, inv_path = sf / "raw_bbox_mask.png", sf / "raw_bbox_mask_inv.png"
        
        if not (img_path and mask_path.exists()): continue

        try:
            convert_image_to_bgr_png(img_path, work_img_dir / f"{stem}.png")
            ratio = compose_final_mask(
                mask_path, inv_path, work_mask_dir / f"{stem}.png",
                mode=args.mask_mode, debug_out=(work_root / f"debug_{stem}.png" if args.debug_masks else None)
            )
            if ratio > 0: prepared += 1
            else: print(f"[WARN] {stem} mask is empty, skipping.")
        except Exception as e:
            print(f"Error processing {stem}: {e}")

    if prepared > 0:
        print(f"Prepared {prepared} images and masks for inpainting.")
        run_iopaint_batch(work_img_dir, work_mask_dir, out_dir, args.device)

if __name__ == "__main__":
    main()
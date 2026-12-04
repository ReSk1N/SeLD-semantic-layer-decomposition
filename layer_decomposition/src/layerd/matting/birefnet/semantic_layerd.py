import os
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms
from skimage.morphology import reconstruction
from sklearn.cluster import KMeans
from scipy.ndimage import distance_transform_edt

# LayerD 原始組件 (請確保路徑正確)
from layerd.models.layerd import LayerD
from layerd.models.helpers import expand_mask, refine_background

# 你的自定義 Builder
from change_structure import build_birefnet


# =========================
# Shape complexity helpers
# =========================
def _safe_div(a, b, eps=1e-9):
    return float(a) / float(b + eps)

def compute_mask_shape_stats(mask_bool: np.ndarray):
    """
    回傳一組可解釋的 shape stats，用來判斷形狀是否太複雜（不只看顏色）。
    mask_bool: HxW bool
    """
    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    H, W = mask_u8.shape[:2]
    area = int(np.count_nonzero(mask_u8))

    if area == 0:
        return {
            "area": 0,
            "perimeter": 0.0,
            "circularity": 0.0,
            "solidity": 0.0,
            "edge_density": 0.0,
            "num_components": 0,
            "num_contours": 0,
            "holes": 0,
        }

    # connected components
    num_labels, labels = cv2.connectedComponents((mask_u8 > 0).astype(np.uint8))
    num_components = int(max(num_labels - 1, 0))

    # contours (use RETR_CCOMP to count holes via hierarchy)
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    num_contours = int(len(contours))

    perimeter = 0.0
    max_area = 0.0
    max_cnt = None
    holes = 0

    if hierarchy is not None and len(hierarchy) > 0:
        # hierarchy: (1, N, 4) => [Next, Prev, First_Child, Parent]
        hier = hierarchy[0]
        for i in range(len(contours)):
            parent = hier[i][3]
            if parent != -1:
                holes += 1

    for cnt in contours:
        a = cv2.contourArea(cnt)
        p = cv2.arcLength(cnt, True)
        perimeter += float(p)
        if a > max_area:
            max_area = float(a)
            max_cnt = cnt

    # circularity: 4*pi*A / P^2
    circularity = 0.0
    if perimeter > 0:
        circularity = float(4.0 * np.pi * area / (perimeter * perimeter + 1e-9))

    # solidity: area / convexHullArea
    solidity = 0.0
    if max_cnt is not None:
        hull = cv2.convexHull(max_cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = float(area / (hull_area + 1e-9))

    # edge density: perimeter / area
    edge_density = float(perimeter / (area + 1e-9))

    return {
        "area": int(area),
        "perimeter": float(perimeter),
        "circularity": float(circularity),
        "solidity": float(solidity),
        "edge_density": float(edge_density),
        "num_components": int(num_components),
        "num_contours": int(num_contours),
        "holes": int(holes),
    }

def shape_not_too_complex_from_stats(stats: dict,
                                    max_components: int = 3,
                                    min_circularity: float = 0.06,
                                    min_solidity: float = 0.45,
                                    max_edge_density: float = 0.08,
                                    max_holes: int = 10):
    if stats["area"] <= 0:
        return False

    cond = (
        stats["num_components"] <= max_components and
        stats["circularity"] >= min_circularity and
        stats["solidity"] >= min_solidity and
        stats["edge_density"] <= max_edge_density and
        stats["holes"] <= max_holes
    )
    return bool(cond)


# =========================
# Color counting helper
# =========================
def count_unique_colors_u8(pixels_u8: np.ndarray, sample_n: int = 12000, threshold: float = 100, cap: int = 10):
    """
    使用 K-Means (k=3) 聚類分析顏色分布。
    - 如果平均簇內平方距離 (intra_srd) <= threshold，代表顏色很集中，回傳 3 (或是你自定義的數量)
    - 否則回傳 5
    """
    if pixels_u8 is None or len(pixels_u8) == 0:
        return 0

    if pixels_u8.dtype != np.uint8:
        pixels_u8 = pixels_u8.astype(np.uint8)
    
    pixels_flat = pixels_u8.reshape(-1, 3)
    n = pixels_flat.shape[0]

    if n > sample_n:
        idx = np.random.choice(n, sample_n, replace=False)
        pixels_sample = pixels_flat[idx]
    else:
        pixels_sample = pixels_flat

    # 執行 K-Means
    kmeans = KMeans(n_clusters=3, n_init='auto', random_state=42)
    kmeans.fit(pixels_sample)

    # 計算平均簇內平方距離
    intra_srd = kmeans.inertia_ / len(pixels_sample)

    print(f"\nintra_std: {intra_srd}\n")

    # 這裡現在可以正確存取 threshold 了
    if intra_srd <= threshold:
        return 2
    else:
        return 5

def robust_rgb_stats(pixels, trim=0.02, method="winsorize"):
    """
    pixels: Nx3 float32/uint8
    trim: 0.02 代表雙尾 2% (2~98 percentile)
    method: "winsorize" (clip) or "trim" (filter)
    回傳: (robust_mean_rgb, robust_std_max, std_per_channel, used_n)
    """
    if pixels is None or len(pixels) == 0:
        return np.array([0., 0., 0.], dtype=np.float32), 0.0, np.array([0., 0., 0.], dtype=np.float32), 0

    x = pixels.astype(np.float32).reshape(-1, 3)

    lo = np.percentile(x, 100 * trim, axis=0)
    hi = np.percentile(x, 100 * (1 - trim), axis=0)

    if method == "trim":
        keep = np.all((x >= lo) & (x <= hi), axis=1)
        x2 = x[keep]
        if len(x2) < 10:  # 太少就退回 winsorize
            x2 = np.clip(x, lo, hi)
    else:
        x2 = np.clip(x, lo, hi)

    mean = x2.mean(axis=0)
    std = x2.std(axis=0)
    return mean, float(std.max()), std, int(len(x2))


class SemanticBiRefNetMatting:
    def __init__(self, hf_card, weight_path, device="cuda"):
        self.device = device
        self.model = build_birefnet(hf_card, num_classes=3)
        print(f"Loading weights from: {weight_path}")

        # 權重載入與結構轉換邏輯
        if weight_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(weight_path, device="cpu")
        else:
            checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "").replace("_orig_mod.", "")
            if name.startswith("squeeze_0."):
                name = name.replace("squeeze_0.", "squeeze_module.0.")
            if name.startswith("decoder.squeeze_module"):
                name = name.replace("decoder.squeeze_module", "squeeze_module")
            new_state_dict[name] = v

        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.to(device)
        self.model.eval()
        self.process_size = (1024, 1024)

    def infer_mask(self, image,
                   low_thresh=0.15,
                   high_thresh=0.6,
                   svg_validity_threshold=0.7,
                   image_validity_threshold=0.7,
                   color_tolerance=25.0,
                   seed_erosion_size=5,

                   # ✅ 新增：shape complexity gate 參數（你可調）
                   shape_gate_enable=True,
                   shape_max_components=3,
                   shape_min_circularity=0.06,
                   shape_min_solidity=0.45,
                   shape_max_edge_density=0.08,
                   shape_max_holes=10,

                   # ✅ 新增：Image seed 顏色數量 gate（<3 => force SVG）
                   force_svg_if_image_seed_unique_colors_lt=3,
                   image_seed_color_sample=12000,

                   **kwargs):
        """
        推論遮罩，並針對 SVG 任務進行種子精煉。
        額外：
        1) SVG 單色模式啟用條件 => seed_std < 12.0 AND shape_not_too_complex
        2) 如果初判是 Image，但 Image seed 內 unique colors < 3 => 強制當作 SVG
        """
        w, h = image.size
        debug_dir = kwargs.get("debug_dir", None)
        debug_tag = kwargs.get("debug_tag", "infer")

        transform = transforms.Compose([
            transforms.Resize(self.process_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        input_tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            preds = self.model(input_tensor)
            if isinstance(preds, (list, tuple)):
                preds = preds[0][-1] if isinstance(preds[0], (list, tuple)) else preds[-1]
            probs = torch.softmax(preds, dim=1).squeeze(0)

            max_bg = probs[0].max().item()
            max_svg = probs[1].max().item()
            max_image = probs[2].max().item()

        # ---------------------------------------
        # 初步任務判定（保留你原邏輯：Image 優先）
        # ---------------------------------------
        selected_initial = None
        if max_image >= image_validity_threshold:
            is_svg_task = False
            target_map = probs[2].detach().cpu().numpy()
            target_class = "Image"
            selected_initial = "Image"
        elif max_svg >= svg_validity_threshold:
            is_svg_task = True
            target_map = probs[1].detach().cpu().numpy()
            target_class = "SVG"
            selected_initial = "SVG"
        else:
            is_svg_task = False
            target_map = probs[2].detach().cpu().numpy()
            target_class = "None"
            selected_initial = "None"

        # ---------------------------------------
        # ✅ 新增：如果初判是 Image，檢查 Image seed 顏色種類
        #    seed 內顏色太少 => 更像 SVG => 強制切換成 SVG
        # ---------------------------------------
        forced_svg = False
        image_seed_unique_colors = None

        # 先用「Image 的 target_map」算 raw_seed candidate（只在初判 Image 時）
        if selected_initial == "Image" and force_svg_if_image_seed_unique_colors_lt is not None:
            image_map = probs[2].detach().cpu().numpy()
            raw_seed_image = (image_map > high_thresh)

            if raw_seed_image.any():
                img_np_for_check = np.array(image.convert("RGB").resize(self.process_size, Image.BILINEAR))
                seed_pixels_u8 = img_np_for_check[raw_seed_image].reshape(-1, 3).astype(np.uint8)

                image_seed_unique_colors = count_unique_colors_u8(
                    seed_pixels_u8,
                    sample_n=image_seed_color_sample,
                    cap=10
                )

                if image_seed_unique_colors < int(force_svg_if_image_seed_unique_colors_lt):
                    # 強制當作 SVG
                    forced_svg = True
                    is_svg_task = True
                    # target_map = probs[1].detach().cpu().numpy()
                    target_class = "SVG(force_from_image_seed_colors)"

        # ---------------------------------------
        # 後續：用 target_map 做 mask
        # ---------------------------------------
        raw_seed = target_map > high_thresh
        potential_mask = target_map > low_thresh

        raw_seed_px = int(raw_seed.sum())
        potential_px = int(potential_mask.sum())

        color_match_mask_full = np.zeros(self.process_size, dtype=bool)

        # single-color debug flags
        base_single = False
        became_single_after_shrink = False
        single_color_mode_used = False

        # std / kmeans debug
        raw_seed_std = None
        erosion_seed_std = None
        seed_std_after = None
        did_kmeans_filter = False
        kmeans_center_dist = None

        # shape debug
        shape_stats_used = None
        shape_ok_used = None

        if is_svg_task:
            if seed_erosion_size > 0:
                kernel = np.ones((seed_erosion_size, seed_erosion_size), np.uint8)
                seed_mask = cv2.erode(raw_seed.astype(np.uint8), kernel, iterations=1) > 0
            else:
                seed_mask = raw_seed

            if seed_mask.any():
                img_np = np.array(image.convert("RGB").resize(self.process_size, Image.BILINEAR))
                seed_coords = np.where(seed_mask)
                seed_pixels = img_np[seed_mask].reshape(-1, 3).astype(np.float32)

                if raw_seed.any():
                    raw_seed_std = float(np.std(img_np[raw_seed], axis=0).max())
                    base_single = (raw_seed_std < 12.0)

                erosion_seed_std = float(np.std(seed_pixels, axis=0).max())

                if len(seed_pixels) >= 10:
                    kmeans = KMeans(n_clusters=2, n_init='auto', random_state=42).fit(seed_pixels)
                    dominant_label = np.argmax(np.bincount(kmeans.labels_))
                    kmeans_center_dist = float(np.linalg.norm(kmeans.cluster_centers_[0] - kmeans.cluster_centers_[1]))

                    if kmeans_center_dist > 20.0:
                        refined_seed_mask = np.zeros_like(seed_mask)
                        refined_seed_mask[
                            seed_coords[0][kmeans.labels_ == dominant_label],
                            seed_coords[1][kmeans.labels_ == dominant_label]
                        ] = True
                        seed_mask = refined_seed_mask
                        did_kmeans_filter = True
                        avg_rgb = kmeans.cluster_centers_[dominant_label]
                    else:
                        avg_rgb = np.mean(seed_pixels, axis=0)
                else:
                    avg_rgb = np.mean(seed_pixels, axis=0)
                    kmeans_center_dist = None
                    did_kmeans_filter = False

                if seed_mask.any():
                    seed_std_after = float(np.std(img_np[seed_mask], axis=0).max())
                else:
                    seed_std_after = 999.0

                became_single_after_shrink = (not base_single) and (seed_std_after < 12.0)

                # shape gate
                if shape_gate_enable and seed_mask.any():
                    shape_stats_used = compute_mask_shape_stats(seed_mask)
                    shape_ok_used = shape_not_too_complex_from_stats(
                        shape_stats_used,
                        max_components=shape_max_components,
                        min_circularity=shape_min_circularity,
                        min_solidity=shape_min_solidity,
                        max_edge_density=shape_max_edge_density,
                        max_holes=shape_max_holes
                    )
                else:
                    shape_stats_used = None
                    shape_ok_used = True

                is_single_color_mode = (seed_std_after is not None and seed_std_after < 12.0) and bool(shape_ok_used)

                if is_single_color_mode:
                    diff = np.sqrt(np.sum((img_np - avg_rgb) ** 2, axis=-1))
                    color_match_mask_full = diff < color_tolerance
                    combined_limit = color_match_mask_full | seed_mask
                    final_mask = reconstruction(seed_mask, combined_limit, method="dilation")
                    single_color_mode_used = True
                else:
                    final_mask = reconstruction(seed_mask, potential_mask, method="dilation")
                    single_color_mode_used = False
            else:
                seed_mask = raw_seed
                final_mask = raw_seed
        else:
            seed_mask = raw_seed
            final_mask = reconstruction(seed_mask, potential_mask, method="dilation")

        final_px = int(np.count_nonzero(final_mask))
        seed_px_final = int(np.count_nonzero(seed_mask))
        total_px = int(self.process_size[0] * self.process_size[1])

        if debug_dir and single_color_mode_used:
            debug_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray((color_match_mask_full * 255).astype(np.uint8)).save(debug_dir / f"{debug_tag}_color_match.png")

        mask_resized = np.array(
            Image.fromarray((final_mask * 255).astype(np.uint8)).resize((w, h), resample=Image.NEAREST)
        )

        # ====== prints ======
        print(f"[{debug_tag}] === BiRefNet infer_mask debug ===")
        print(f"[{debug_tag}] Scores (max): BG={max_bg:.4f} | SVG={max_svg:.4f} | Image={max_image:.4f} | selected={target_class} | is_svg={is_svg_task}")
        print(f"[{debug_tag}] Thresholds: low={low_thresh:.3f}, high={high_thresh:.3f}, svg_valid={svg_validity_threshold:.3f}, image_valid={image_validity_threshold:.3f}")

        if selected_initial == "Image":
            print(f"[{debug_tag}] Image-seed unique-colors check: unique_colors={image_seed_unique_colors} | "
                  f"force_svg_if_lt={force_svg_if_image_seed_unique_colors_lt} | forced_svg={forced_svg}")

        print(f"[{debug_tag}] Mask criteria(px): raw_seed={raw_seed_px} ({raw_seed_px/total_px:.4f}) | "
              f"seed(after erosion/kmeans)={seed_px_final} ({seed_px_final/total_px:.4f}) | "
              f"potential={potential_px} ({potential_px/total_px:.4f}) | final={final_px} ({final_px/total_px:.4f})")

        if is_svg_task:
            print(f"[{debug_tag}] SVG single-color status: base_single(raw_seed_std<12.0)={base_single} "
                  f"(raw_seed_std={raw_seed_std}) | became_single_after_shrink={became_single_after_shrink} "
                  f"(erosion_std={erosion_seed_std}, after_std={seed_std_after})")

            print(f"[{debug_tag}] SVG seed refine: seed_erosion_size={seed_erosion_size} | "
                  f"kmeans_center_dist={kmeans_center_dist} | did_kmeans_filter={did_kmeans_filter} | "
                  f"single_color_mode_used={single_color_mode_used} (color_match + combined_limit) | color_tolerance={color_tolerance}")

            if shape_gate_enable:
                if shape_stats_used is None:
                    print(f"[{debug_tag}] Shape gate: enabled=True but shape_stats=None (seed empty?) => shape_ok={shape_ok_used}")
                else:
                    print(f"[{debug_tag}] Shape gate stats: area={shape_stats_used['area']} | perimeter={shape_stats_used['perimeter']:.2f} | "
                          f"circularity={shape_stats_used['circularity']:.4f} | solidity={shape_stats_used['solidity']:.4f} | "
                          f"edge_density={shape_stats_used['edge_density']:.4f} | components={shape_stats_used['num_components']} | "
                          f"holes={shape_stats_used['holes']} | shape_ok={shape_ok_used}")
                    print(f"[{debug_tag}] Shape gate thresholds: max_components={shape_max_components}, min_circularity={shape_min_circularity}, "
                          f"min_solidity={shape_min_solidity}, max_edge_density={shape_max_edge_density}, max_holes={shape_max_holes}")

        print(f"[{debug_tag}] =================================\n")

        debug_data = {
            "is_svg": is_svg_task,
            "selected": target_class,
            "selected_initial": selected_initial,
            "forced_svg_from_image_seed_colors": forced_svg,
            "image_seed_unique_colors": image_seed_unique_colors,
            "scores": {"BG": max_bg, "SVG": max_svg, "Image": max_image},
            "thresholds": {
                "low": low_thresh, "high": high_thresh,
                "svg_valid": svg_validity_threshold, "image_valid": image_validity_threshold
            },
            "mask_px": {
                "raw_seed": raw_seed_px,
                "seed": seed_px_final,
                "potential": potential_px,
                "final": final_px,
                "total": total_px
            },
            "svg_single_color": {
                "base_single": base_single,
                "became_single_after_shrink": became_single_after_shrink,
                "single_color_mode_used": single_color_mode_used,
                "raw_seed_std": raw_seed_std,
                "erosion_seed_std": erosion_seed_std,
                "seed_std_after": seed_std_after,
                "kmeans_center_dist": kmeans_center_dist,
                "did_kmeans_filter": did_kmeans_filter,
                "shape_gate_enable": shape_gate_enable,
                "shape_ok_used": shape_ok_used,
                "shape_stats_used": shape_stats_used,
            }
        }

        return mask_resized > 127, debug_data


class SemanticLayerD(LayerD):
    def __init__(self, matting_weight_path, device="cuda"):
        super().__init__(matting_hf_card="ZhengPeng7/BiRefNet", device=device, fg_refine=False, bg_refine=True)
        self.matting_model = SemanticBiRefNetMatting("ZhengPeng7/BiRefNet", matting_weight_path, device)

    def _draw_mask_on_image(self, image_np, mask, color=(0, 255, 0), thickness=3):
        canvas = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        contours, _ = cv2.findContours((mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, thickness)
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def _distance_inpaint_rgb(self, rgb: np.ndarray, mask: np.ndarray):
        """
        用距離轉換做最簡單的 inpaint：把 mask=True 的洞，用最近的 mask=False 像素顏色補起來。
        rgb: HxWx3 uint8
        mask: HxW bool (True = 需要補的區域，例如 hard_mask)
        """
        if mask is None or not np.any(mask):
            return rgb

        # distance_transform_edt: 對「非洞」做距離圖，並回傳最近非洞像素的座標索引
        # 這裡要給它「非洞」= ~mask
        _, (iy, ix) = distance_transform_edt((~mask).astype(np.uint8), return_indices=True)

        filled = rgb.copy()
        filled[mask] = rgb[iy[mask], ix[mask]]
        return filled

    def _decompose_step(self, image, inpainting_dir, **kwargs):
        kwargs.setdefault("seed_erosion_size", 5)
        debug_tag = kwargs.get("debug_tag", "step")
        image_rgb = np.array(image.convert("RGB"))
        kernel_size = self._calc_kernel_size(image)
        h, w, _ = image_rgb.shape

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        complexity = np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_64F)))

        kwargs["debug_dir"] = inpainting_dir
        kwargs["debug_tag"] = debug_tag
        hard_mask, debug_info = self.matting_model.infer_mask(image, **kwargs)

        is_svg_task = debug_info.get("is_svg", False)
        scores = debug_info.get("scores")

        print(f"[{debug_tag}] === Iteration summary ===")
        print(f"[{debug_tag}] Task selected: {debug_info.get('selected')} | is_svg={is_svg_task} | "
              f"Scores: BG={scores['BG']:.4f} SVG={scores['SVG']:.4f} Image={scores['Image']:.4f}")
        if debug_info.get("selected_initial") == "Image":
            print(f"[{debug_tag}] Forced SVG from image-seed-colors: {debug_info.get('forced_svg_from_image_seed_colors')} | "
                  f"image_seed_unique_colors={debug_info.get('image_seed_unique_colors')}")

        if is_svg_task:
            sc = debug_info.get("svg_single_color", {})
            print(f"[{debug_tag}] SVG single-color: base_single={sc.get('base_single')} | "
                  f"became_single_after_shrink={sc.get('became_single_after_shrink')} | "
                  f"mode_used={sc.get('single_color_mode_used')} (color_match + combined_limit)")
            print(f"[{debug_tag}] SVG seed stds: raw_seed_std={sc.get('raw_seed_std')} | "
                  f"erosion_seed_std={sc.get('erosion_seed_std')} | seed_std_after={sc.get('seed_std_after')} | "
                  f"kmeans_center_dist={sc.get('kmeans_center_dist')} | did_kmeans_filter={sc.get('did_kmeans_filter')}")
            if sc.get("shape_gate_enable", False):
                print(f"[{debug_tag}] Shape gate: shape_ok={sc.get('shape_ok_used')} | stats={sc.get('shape_stats_used')}")

        mp = debug_info.get("mask_px", {})
        print(f"[{debug_tag}] Mask criteria(px): raw_seed={mp.get('raw_seed')} | seed={mp.get('seed')} | "
              f"potential={mp.get('potential')} | final={mp.get('final')}")
        print(f"[{debug_tag}] Global complexity(Laplacian mean abs): {complexity:.4f}")
        print(f"[{debug_tag}] =========================\n")

        if hard_mask.sum() == 0 or np.mean(hard_mask) > 0.99:
            return None, image, True, None

        inpaint_mask = expand_mask(hard_mask, kernel_size=kernel_size)

        outer_ring = expand_mask(inpaint_mask, kernel_size=7) ^ inpaint_mask
        boundary_pixels = image_rgb[outer_ring].reshape(-1, 3).astype(np.float32)

        if len(boundary_pixels) > 0 and len(np.unique(boundary_pixels, axis=0)) > 1:
            kmeans = KMeans(n_clusters=2, n_init='auto', random_state=0).fit(boundary_pixels)
            centers, labels = kmeans.cluster_centers_, kmeans.labels_
            color_dist = np.linalg.norm(centers[0] - centers[1])

            std_0 = np.std(boundary_pixels[labels == 0], axis=0).max() if np.any(labels == 0) else 0.0
            std_1 = np.std(boundary_pixels[labels == 1], axis=0).max() if np.any(labels == 1) else 0.0
            max_intra_std = max(std_0, std_1)
        else:
            centers = [np.mean(boundary_pixels, axis=0)] * 2 if len(boundary_pixels) > 0 else [np.array([0, 0, 0])] * 2
            labels = np.zeros(len(boundary_pixels))
            color_dist = 0.0
            std_0 = 0.0
            std_1 = 0.0
            max_intra_std = 0.0

        bg_np = image_rgb.copy()
        is_terminal = False
        extra_fg = None
        strategy = ""

        major_idx = 0
        major_area_complexity = 0.0

        # =================================================================
        # 第一階段：背景顏色分佈分析 (僅針對 SVG 任務執行預計算)
        # =================================================================
        if (color_dist >= 15.0 or max_intra_std < 5.0) and len(boundary_pixels) > 0:
            # 1. 根據之前的 K-Means 結果 (labels)，統計哪種顏色出現次數多
            counts = np.bincount(labels.astype(int))
            # 2. 定義出現次數少的是「次要色 (minor)」，次數多的是「主要背景色 (major)」
            minor_idx, major_idx = np.argmin(counts), np.argmax(counts)
        
            # 3. 將整張圖攤平，計算每個像素與這兩個顏色中心點的「歐幾里得距離」
            flat_img = image_rgb.reshape(-1, 3).astype(np.float32)
            dist_to_minor = np.linalg.norm(flat_img - centers[minor_idx], axis=1) # 距離次要色中心
            dist_to_major = np.linalg.norm(flat_img - centers[major_idx], axis=1) # 距離主要色中心
        
            # 4. 建立「主要背景遮罩」：
            #    判斷條件：(像素更接近主要色中心) 且 (該像素不屬於原本已拔掉的前景物件)
            major_mask = (dist_to_major < dist_to_minor).reshape(h, w) & (~hard_mask)
        
            # 5. 計算「背景區域」的複雜度：
            #    利用 Laplacian 算子檢測邊緣，並計算 major_mask 區域內的平均梯度值
            if major_mask.any():
                laplacian_abs = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
                major_area_complexity = np.mean(laplacian_abs[major_mask])
        
        
        # =================================================================
        # 第二階段：背景重建策略判定 (三選一)
        # =================================================================
        
        # --- 策略 A：單色填充結束 (整個背景就是一塊純色) ---
        rb_mean, rb_std_max, rb_std_ch, rb_n = robust_rgb_stats(boundary_pixels, trim=0.2, method="winsorize")

        print(f"[{debug_tag}] robust boundary: n_used={rb_n} | rb_std_max={rb_std_max:.4f} | rb_std_ch={rb_std_ch} | rb_mean={rb_mean}")
        
        # 你可以先從 3~6 之間試（SVG 背景通常很低）
        single_color_std_th = 7.0
        
        # ✅ 新策略A：用 robust std 判斷單色（不再看 color_dist）
        if rb_std_max < single_color_std_th:
            bg_np[:] = rb_mean.astype(np.uint8)
            strategy = f"Single-Color End (robust std<{single_color_std_th}, trim=2%)"
            is_terminal = True
        
        # --- 策略 B：雙色圖層分割 (背景由兩塊純色構成，例如插畫) ---
        elif (max_intra_std < 5.0 and major_area_complexity < 5.0 and len(boundary_pixels) > 0):

            strategy = f"Dual-Color Split + DistanceInpaint (Major Comp: {major_area_complexity:.2f})"
            is_terminal = True
        
            # ============================
            # 0) Distance inpainting (NN)
            # ============================
            # 填補前景產生的洞，得到一個完整的背景估計圖
            _, (nn_y, nn_x) = distance_transform_edt(hard_mask.astype(np.uint8), return_indices=True)
            
            inpaint_nn = image_rgb.copy()
            inpaint_nn[hard_mask] = image_rgb[nn_y[hard_mask], nn_x[hard_mask]]
            
            # =========================================
            # 1) 全局分類：將整張「補好洞的圖」切分為 Major / Minor
            # =========================================
            flat_inpaint = inpaint_nn.reshape(-1, 3).astype(np.float32)
            dist_to_minor = np.linalg.norm(flat_inpaint - centers[minor_idx], axis=1)
            dist_to_major = np.linalg.norm(flat_inpaint - centers[major_idx], axis=1)
            
            # 這裡不加 (~hard_mask)，讓 Mask 覆蓋全圖，包含補洞後的區域
            full_minor_mask = (dist_to_minor < dist_to_major).reshape(h, w)
            full_major_mask = ~full_minor_mask
            
            # =========================================
            # 2) extra_fg: 包含原本的 Minor 區域 + 補洞後屬於 Minor 的區域
            # =========================================
            extra_fg = None
            if full_minor_mask.any():
                # 建立 RGBA 圖層
                # 注意：這裡的顏色來源要考慮清楚
                # 如果要保留原始質感，非洞區用 image_rgb；洞區用 inpaint_nn (其實兩者在 full_minor_mask 下是一致的)
                m_fg_np = np.zeros((h, w, 4), dtype=np.uint8)
                m_fg_np[full_minor_mask, :3] = inpaint_nn[full_minor_mask]
                m_fg_np[full_minor_mask, 3] = 255
                extra_fg = Image.fromarray(m_fg_np, "RGBA")
            
            # =========================================
            # 3) bg_np: 徹底純色化 (Major Center)
            # =========================================
            # 既然是策略 B (插畫/雙色背景)，背景直接給純色最乾淨
            bg_np = np.full((h, w, 3), centers[major_idx], dtype=np.uint8)
            
            # 如果你希望背景仍保有原本 Major 區域的紋理（雖然標準差很小），則改用下行：
            # bg_np = inpaint_nn.copy()
            # bg_np[full_minor_mask] = centers[major_idx].astype(np.uint8)
        
        # --- 策略 C：AI 模型修補 (背景太複雜，無法用簡單色塊解決) ---
        else:
            # 當不符合上述簡單情況，或者不是 SVG 任務時，執行保底方案
            # 動作：使用 LaMa 等 Inpainting 模型根據 inpaint_mask 推測並修補背景
            bg_np = self.inpaint_model(image_rgb, inpaint_mask)
            strategy = f"Inpainting (Major Comp: {major_area_complexity:.2f})"
            is_terminal = False # 背景可能還很複雜，交給下一輪迭代繼續嘗試拆解

        if inpainting_dir:
            inpainting_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(bg_np).save(inpainting_dir / f"{debug_tag}_bg.png")
            Image.fromarray(self._draw_mask_on_image(image_rgb, hard_mask)).save(inpainting_dir / f"{debug_tag}_mask.png")

        print(f"[{debug_tag}] === Background stats ===")
        if boundary_pixels.shape[0] > 0:
            boundary_std = float(np.std(boundary_pixels, axis=0).max())
            boundary_mean = np.mean(boundary_pixels, axis=0)
        else:
            boundary_std = 0.0
            boundary_mean = np.array([0.0, 0.0, 0.0])

        print(f"[{debug_tag}] boundary_pixels: n={len(boundary_pixels)} | boundary_std(maxRGB)={boundary_std} | boundary_mean={boundary_mean}")

        if len(boundary_pixels) > 0:
            counts = np.bincount(labels.astype(int))
            total = counts.sum() if counts.sum() > 0 else 1
            major_ratio = float(counts[major_idx] / total) if len(counts) > 0 else 1.0
            minor_ratio = float(1.0 - major_ratio)
        else:
            major_ratio = 1.0
            minor_ratio = 0.0

        print(f"[{debug_tag}] kmeans centers dist(color_dist)={color_dist:.4f} | intra stds: std0={std_0:.4f}, std1={std_1:.4f}, "
              f"max_intra_std={max_intra_std:.4f} | major_ratio={major_ratio} | minor_ratio={minor_ratio}")
        print(f"[{debug_tag}] complexity: global={complexity:.4f} | major_area_complexity={major_area_complexity:.4f}")
        if 'major_mask' in locals() and major_mask is not None:
            print(f"[{debug_tag}] major_mask area={int(major_mask.sum())} ({major_mask.mean():.6f})")
        print(f"[{debug_tag}] Strategy: {strategy}")
        print(f"[{debug_tag}] ========================\n")

        fg_rgba = np.dstack([image_rgb.copy(), (hard_mask * 255).astype(np.uint8)])
        fg_rgba[~hard_mask, :3] = 0
        return Image.fromarray(fg_rgba, "RGBA"), Image.fromarray(bg_np, "RGB"), is_terminal, extra_fg

    def decompose(self, image, inpainting_dir, max_iterations=5, **kwargs):
        current = image.convert("RGB")
        extracted_layers = []
        for it in range(max_iterations):
            tag = f"{kwargs.get('debug_base_tag', 'sample')}_iter{it:02d}"
            kwargs["debug_tag"] = tag
            fg, bg, is_terminal, extra_fg = self._decompose_step(current, inpainting_dir, **kwargs)
            if fg is not None:
                extracted_layers.append(fg)
            if extra_fg is not None:
                extracted_layers.append(extra_fg)
            current = bg
            if is_terminal:
                break
        return [current] + list(reversed(extracted_layers))

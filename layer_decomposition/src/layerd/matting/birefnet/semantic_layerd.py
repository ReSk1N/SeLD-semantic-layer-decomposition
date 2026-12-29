import os
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms
from skimage.morphology import reconstruction, dilation, square, disk

from layerd.models.layerd import LayerD
from layerd.models.helpers import expand_mask, refine_background
from change_structure import build_birefnet

class SemanticBiRefNetMatting:
    def __init__(self, hf_card, weight_path, device="cuda"):
        self.device = device
        self.model = build_birefnet(hf_card, num_classes=3)
        print(f"Loading weights from: {weight_path}")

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

    def _keep_primary_component_group(self, mask, distance_threshold_ratio=0.15):
        h, w = mask.shape
        mask_uint8 = (mask * 255).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

        if num_labels <= 2:
            return mask

        components = []
        for i in range(1, num_labels):
            components.append({
                "label": i,
                "area": stats[i, cv2.CC_STAT_AREA],
                "centroid": centroids[i],
                "bbox": stats[i, :4]
            })

        components.sort(key=lambda x: x["area"], reverse=True)
        primary = components[0]
        
        group_labels = {primary["label"]}
        group_centroids = [primary["centroid"]]
        others = components[1:]
        
        diag_len = np.sqrt(w**2 + h**2)
        dist_thresh = diag_len * distance_threshold_ratio

        changed = True
        while changed:
            changed = False
            remaining = []
            for comp in others:
                cx, cy = comp["centroid"]
                is_close = False
                for gx, gy in group_centroids:
                    dist = np.sqrt((cx - gx)**2 + (cy - gy)**2)
                    if dist < dist_thresh:
                        is_close = True
                        break
                
                if is_close:
                    group_labels.add(comp["label"])
                    group_centroids.append(comp["centroid"])
                    changed = True 
                else:
                    remaining.append(comp)
            others = remaining

        new_mask = np.zeros_like(mask)
        for label_id in group_labels:
            new_mask[labels == label_id] = True
            
        return new_mask

    def infer_mask(self, image, low_thresh=0.10, high_thresh=0.40, color_tolerance=30.0, **kwargs):
        w, h = image.size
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
            
            # map_svg (Class 1) 和 map_obj (Class 2)
            map_svg = probs[1].detach().cpu().numpy()
            map_obj = probs[2].detach().cpu().numpy()

        # Boost mid/small photo blobs (<30% canvas) so stickers peel before background SVGs
        obj_seed = (map_obj > 0.2).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(obj_seed, connectivity=8)

        total_pixels = self.process_size[0] * self.process_size[1]
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if 500 < area < 0.30 * total_pixels:
                blob_mask = (labels == i)
                map_obj[blob_mask] = np.clip(map_obj[blob_mask] + 0.4, 0, 1)

        target_map = np.maximum(map_svg, map_obj)

        max_conf = target_map.max()
        current_high_thresh = high_thresh
        if max_conf < high_thresh:
            current_high_thresh = max(max_conf * 0.9, 0.35)

        seed_mask = target_map > current_high_thresh
        potential_mask = target_map > low_thresh
        
        if seed_mask.any():
            img_np = np.array(image.convert("RGB").resize(self.process_size, Image.BILINEAR))
            seed_colors = img_np[seed_mask]
            
            if np.std(seed_colors, axis=0).max() < 15.0:
                target_color = np.mean(seed_colors, axis=0)
                diff = np.sqrt(np.sum((img_np - target_color)**2, axis=-1))
                color_match_mask = diff < color_tolerance 
                combined_limit = (potential_mask | color_match_mask)
                final_mask = reconstruction(seed_mask, combined_limit, method="dilation")
            else:
                final_mask = reconstruction(seed_mask, potential_mask, method="dilation")
        else:
            final_mask = seed_mask

        final_mask = self._keep_primary_component_group(final_mask, distance_threshold_ratio=0.15)
        mask_resized = np.array(Image.fromarray((final_mask * 255).astype(np.uint8)).resize((w, h), resample=Image.NEAREST))
        return mask_resized > 127


class SemanticLayerD(LayerD):
    def __init__(self, matting_weight_path, device="cuda"):
        super().__init__(matting_hf_card="ZhengPeng7/BiRefNet", device=device, fg_refine=False, bg_refine=True)
        self.matting_model = SemanticBiRefNetMatting("ZhengPeng7/BiRefNet", matting_weight_path, device)

    def _is_mask_touching_borders(self, mask, touch_ratio_threshold=0.3):
        top_edge = mask[0, :]
        bottom_edge = mask[-1, :]
        left_edge = mask[:, 0]
        right_edge = mask[:, -1]
        
        sides_touching = 0
        if top_edge.mean() > touch_ratio_threshold: sides_touching += 1
        if bottom_edge.mean() > touch_ratio_threshold: sides_touching += 1
        if left_edge.mean() > touch_ratio_threshold: sides_touching += 1
        if right_edge.mean() > touch_ratio_threshold: sides_touching += 1
        
        return sides_touching >= 3

    def _analyze_segmentation_quality(self, image_rgb, mask):
        """品質檢查"""
        h, w, _ = image_rgb.shape
        mask_pixels = mask.sum()
        area_ratio = mask_pixels / (h * w)

        if area_ratio > 0.99 or mask_pixels == 0:
            return True 
            
        bg_pixels = image_rgb[~mask]
        if len(bg_pixels) == 0: return True

        bg_std = np.std(bg_pixels, axis=0).max()
        
        # 1. 停止條件
        if area_ratio > 0.85 and bg_std < 10.0:
            print(f"    [Reject] Huge layer ({area_ratio:.2f}) with CLEAN remainder. Stop here.")
            return True

        # 2. 幾何過濾 (邊界檢查)
        is_background_shape = self._is_mask_touching_borders(mask, touch_ratio_threshold=0.8)
        if area_ratio > 0.60 and is_background_shape:
            print(f"    [Reject] Mask looks like background geometry (Area: {area_ratio:.2f}, Touches borders).")
            return True

        # 3. 碎片過濾
        mask_uint8 = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour_areas = [cv2.contourArea(c) for c in contours]
            total_contour_area = sum(contour_areas)
            sorted_areas = sorted(contour_areas, reverse=True)
            if total_contour_area > 0:
                top_5_area = sum(sorted_areas[:5])
                dominance = top_5_area / total_contour_area
                if len(contours) > 50 and dominance < 0.4:
                    print(f"    [Reject] High fragmentation.")
                    return True

        return False
    def _mathematical_inpaint(self, image_rgb, mask, radius=5):
        """OpenCV Telea fallback to clear faint LaMa ghosts without hallucinating objects."""
        mask_uint8 = (mask * 255).astype(np.uint8)
        return cv2.inpaint(image_rgb, mask_uint8, radius, cv2.INPAINT_TELEA)

    def _decompose_step(self, image, inpainting_dir, cumulative_mask=None, **kwargs):
        debug_tag = kwargs.get("debug_tag", "step")
        image_rgb = np.array(image.convert("RGB"))
        kernel_size = self._calc_kernel_size(image)

        hard_mask = self.matting_model.infer_mask(image, **kwargs)
        if hard_mask.sum() == 0:
            return "STOP", None, None, image

        # Stop if mask covers a large canvas-bordering region (likely the backdrop itself)
        h, w = hard_mask.shape
        mask_area_ratio = hard_mask.sum() / (h * w)
        is_background_shape = self._is_mask_touching_borders(hard_mask, touch_ratio_threshold=0.3)
        if mask_area_ratio > 0.2 and is_background_shape:
            print(f"    [Reject] Background geometry (Area: {mask_area_ratio:.2f}). Stopping.")
            return "STOP", None, None, image

        # Ghost detection: if >80% overlaps already-peeled regions, wipe with Telea inpaint
        if cumulative_mask is not None:
            cumulative_dilated = dilation(cumulative_mask, square(5))
            intersection = np.logical_and(hard_mask, cumulative_dilated).sum()
            mask_area = hard_mask.sum()
            overlap_ratio = intersection / mask_area if mask_area > 0 else 0

            if overlap_ratio > 0.80:
                print(f"    [Ghost Detected] Overlap {overlap_ratio*100:.1f}%. Cleaning up with Telea inpaint...")
                if isinstance(kernel_size, tuple):
                    ghost_kernel = (kernel_size[0] + 20, kernel_size[1] + 20)
                else:
                    ghost_kernel = kernel_size + 20

                inpaint_mask = expand_mask(hard_mask, kernel_size=ghost_kernel)
                bg_np = self._mathematical_inpaint(image_rgb, inpaint_mask, radius=5)

                if inpainting_dir:
                    Image.fromarray(bg_np).save(inpainting_dir / f"{debug_tag}_ghost_math_cleanup.png")

                return "GHOST", None, hard_mask, Image.fromarray(bg_np, "RGB")

        if self._analyze_segmentation_quality(image_rgb, hard_mask):
            return "STOP", None, None, image

        inpaint_mask = expand_mask(hard_mask, kernel_size=kernel_size)
        
        if inpainting_dir:
            inpainting_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray((inpaint_mask * 255).astype(np.uint8)).save(inpainting_dir / f"{debug_tag}_inpaint_mask.png")

        bg_np = self.inpaint_model(image_rgb, inpaint_mask)

        if self.bg_refine:
            bg_np = refine_background(bg_np, inpaint_mask, self.bg_refine_num_colors, self._bg_refine_n_outer_ratio)
            
        if inpainting_dir:
            Image.fromarray(bg_np).save(inpainting_dir / f"{debug_tag}_inpainted_result.png")

        alpha = (hard_mask * 255).astype(np.uint8)
        fg_rgba = np.dstack([image_rgb.copy(), alpha])
        fg_rgba[~hard_mask, :3] = 0
        
        return "OK", Image.fromarray(fg_rgba, "RGBA"), hard_mask, Image.fromarray(bg_np, "RGB")

    def decompose(self, image, inpainting_dir, max_iterations=12, **kwargs):
        if inpainting_dir:
            inpainting_dir = Path(inpainting_dir)
            inpainting_dir.mkdir(parents=True, exist_ok=True)
        
        current = image.convert("RGB")
        extracted_layers = []
        
        w, h = current.size
        cumulative_mask = np.zeros((h, w), dtype=bool)
        
        layer_count = 0
        ghost_retry_count = 0
        MAX_GHOST_RETRIES = 3 
        
        while layer_count < max_iterations:
            tag = f"{kwargs.get('debug_base_tag', 'sample')}_iter{layer_count:02d}_retry{ghost_retry_count}"
            
            status, fg, mask_used, bg = self._decompose_step(current, inpainting_dir, cumulative_mask=cumulative_mask, debug_tag=tag, **kwargs)
            
            if status == "STOP":
                break
            
            elif status == "GHOST":
                current = bg
                ghost_retry_count += 1
                if ghost_retry_count >= MAX_GHOST_RETRIES:
                    print("    [Warning] Max ghost retries reached. Stopping decomposition.")
                    break
                continue
            
            elif status == "OK":
                ghost_retry_count = 0
                cumulative_mask = np.logical_or(cumulative_mask, mask_used)
                extracted_layers.append(fg)
                current = bg
                layer_count += 1
            
        return [current] + list(reversed(extracted_layers))
import logging
import io
import random
import numpy as np
import torch
from PIL import Image
from torch.utils import data
from torchvision import transforms
from datasets import load_dataset

# Prevent PIL DecompressionBombError for very large images
Image.MAX_IMAGE_PIXELS = None
logger = logging.getLogger(__name__)

class SemanticLayerDataset(data.Dataset):
    def __init__(
        self,
        hf_path: str,  # HuggingFace path or local path
        split: str = "train",
        image_size: tuple[int, int] = (1024, 1024),
        is_train: bool = True,
        preproc_methods: list[str] | None = None,
        max_samples: int | None = None
    ) -> None:
        """
        Custom Dataset for 3-Class Semantic Layer Decomposition with Random Peeling.
        Uses `load_dataset` for efficient handling.
        """
        if preproc_methods is None:
            preproc_methods = ["flip", "rotate"] if is_train else []
            
        self.image_size = image_size
        self.is_train = is_train
        self.preproc_methods = preproc_methods

        # --- 1. Load Data with Hugging Face Datasets ---
        logger.info(f"Loading dataset from {hf_path} ({split})...")
        
        # Check if local parquet file pattern
        if hf_path.endswith(".parquet") or "*" in hf_path:
             self.dataset = load_dataset("parquet", data_files=hf_path, split=split)
        else:
             self.dataset = load_dataset(hf_path, split=split)
             
        if max_samples is not None:
            self.dataset = self.dataset.select(range(max_samples))
            
        logger.info(f"Loaded {len(self.dataset)} samples.")

        # --- 2. Transforms ---
        # Image: Normalize to ImageNet stats
        self.transform_image = transforms.Compose([
            transforms.ToTensor(), # Converts [0,255] -> [0.0, 1.0]
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        # Label: Simple Tensor conversion (keeps values 0,1,2 intact)
        self.transform_label = transforms.Compose([
             transforms.ToTensor(), # Note: ToTensor divides by 255 if input is int8 image!
                                    # We will handle integer preservation manually below.
        ])

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.dataset[index]
        
        try:
            # --- 3. Determine Peeling Depth ---
            # Randomly select how many layers are "remaining" in the image.
            
            # Count valid layers (excluding Text)
            # HF dataset might return list directly
            types = row['type']
            valid_indices = [i for i, t in enumerate(types) if t != 1]
            
            if len(valid_indices) < 1:
                return self._empty_sample()

            # Randomly pick a 'Target Layer' from the valid stack
            target_valid_idx = random.randint(0, len(valid_indices) - 1)
            target_abs_idx = valid_indices[target_valid_idx]
            
            # --- 4. Assemble Input (Composite up to Target) ---
            # This renders the image as if layers ABOVE target_abs_idx were removed
            input_image = self._assemble_partial_composite(row, target_abs_idx)
            
            # --- 5. Assemble Target (Semantic Mask of Top Layer) ---
            target_mask = self._get_single_layer_semantic_mask(row, target_abs_idx, input_image.size)

            # --- 6. Augmentation ---
            if self.is_train:
                input_image, target_mask = self._semantic_preproc(input_image, target_mask)

            # --- 7. Final Resize & Convert ---
            # We resize HERE to ensure exact dimensions for batching
            # Standard Bilinear for Image
            input_image = input_image.resize(self.image_size, Image.BILINEAR)
            image_tensor = self.transform_image(input_image)
            
            # NEAREST for Label (Crucial for class IDs)
            target_mask = target_mask.resize(self.image_size, Image.NEAREST)
            label_np = np.array(target_mask, dtype=np.int64)
            label_tensor = torch.from_numpy(label_np).unsqueeze(0) # [1, H, W]

            return image_tensor, label_tensor

        except Exception as e:
            logger.warning(f"Error loading sample {index}: {e}")
            return self._empty_sample()

    def _render_layer_pil(self, img_data, w, h, angle):
        """Helper to load, resize and rotate a single layer."""
        # Handle HF dataset image format (it might already be PIL or dict/bytes)
        layer_img = None
        
        if isinstance(img_data, Image.Image):
             layer_img = img_data.convert("RGBA")
        elif isinstance(img_data, dict) and 'bytes' in img_data:
             layer_img = Image.open(io.BytesIO(img_data['bytes'])).convert("RGBA")
        elif isinstance(img_data, bytes):
             layer_img = Image.open(io.BytesIO(img_data)).convert("RGBA")
             
        if layer_img is None: return None

        # Resize
        target_w, target_h = max(1, int(w)), max(1, int(h))
        layer_img = layer_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        
        # Rotate (Crello angle is usually clockwise -> negative for PIL)
        if angle != 0:
            layer_img = layer_img.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
            
        return layer_img

    def _calculate_paste_position(self, left, top, orig_w, orig_h, new_w, new_h):
        """Calculates paste coordinates centering the rotated image."""
        cx = left + orig_w / 2
        cy = top + orig_h / 2
        paste_x = int(cx - new_w / 2)
        paste_y = int(cy - new_h / 2)
        return paste_x, paste_y

    def _assemble_partial_composite(self, row, target_idx) -> Image.Image:
        """Composites layers [0 ... target_idx] excluding Text."""
        c_w = row.get('canvas_width', 1080)
        c_h = row.get('canvas_height', 1080)
        canvas = Image.new("RGBA", (int(c_w), int(c_h)), (0, 0, 0, 0))
        
        # Iterate from bottom up to target
        # Note: HF dataset columns are lists
        for i in range(len(row['type'])):
            if i > target_idx: break 
            if row['type'][i] == 1: continue 
            
            layer_img = self._render_layer_pil(
                row['image'][i], 
                row['width'][i], row['height'][i], row['angle'][i]
            )
            if layer_img is None: continue
            
            px, py = self._calculate_paste_position(
                row['left'][i], row['top'][i],
                row['width'][i], row['height'][i],
                layer_img.width, layer_img.height
            )
            
            # Proper composition
            temp_layer = Image.new("RGBA", canvas.size, (0,0,0,0))
            temp_layer.paste(layer_img, (px, py))
            canvas = Image.alpha_composite(canvas, temp_layer)

        # Flatten to RGB
        bg = Image.new("RGB", canvas.size, (255, 255, 255))
        bg.paste(canvas, mask=canvas.split()[3])
        return bg

    def _get_single_layer_semantic_mask(self, row, layer_idx, size) -> Image.Image:
        """Generates 3-Class Semantic Mask (0:BG, 1:SVG, 2:Image)"""
        mask_canvas = Image.new("RGBA", size, (0,0,0,0))
        
        # Determine Class
        t = row['type'][layer_idx]
        class_id = 0
        if t == 0: class_id = 1       # SvgElement
        elif t == 2 or t == 4: class_id = 2  # ImageElement
        elif t == 3: class_id = 1     # Background (treat as vector)

        if class_id > 0:
            layer_img = self._render_layer_pil(
                row['image'][layer_idx],
                row['width'][layer_idx], row['height'][layer_idx], row['angle'][layer_idx]
            )
            
            if layer_img:
                px, py = self._calculate_paste_position(
                    row['left'][layer_idx], row['top'][layer_idx],
                    row['width'][layer_idx], row['height'][layer_idx],
                    layer_img.width, layer_img.height
                )
                mask_canvas.paste(layer_img, (px, py))

        # Extract Alpha -> Semantic Mask
        alpha = np.array(mask_canvas.split()[3])
        semantic_mask = np.zeros_like(alpha, dtype=np.uint8)
        
        # Paint class_id where visible
        semantic_mask[alpha > 127] = class_id
        
        return Image.fromarray(semantic_mask, mode="L")

    def _semantic_preproc(self, image, label):
        """Augmentation that keeps labels as integers."""
        if "flip" in self.preproc_methods and random.random() > 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            
        if "rotate" in self.preproc_methods and random.random() > 0.5:
            angle = random.randint(-15, 15)
            image = image.rotate(angle, Image.Resampling.BICUBIC)
            label = label.rotate(angle, Image.Resampling.NEAREST) 
            
        return image, label

    def _empty_sample(self):
        """Returns dummy tensors."""
        img = torch.zeros(3, self.image_size[1], self.image_size[0]) # C, H, W
        lbl = torch.zeros(1, self.image_size[1], self.image_size[0], dtype=torch.long)
        return img, lbl
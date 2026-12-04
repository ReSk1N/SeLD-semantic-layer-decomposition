import torch
import numpy as np
import random
import math
from torch.utils.data import Dataset
from datasets import load_dataset
from PIL import Image
from torchvision import transforms

class HFMattingDataset(Dataset):
    def __init__(self, hf_path, split="train", size=1024, max_samples=None):
        print(f"Loading HF Dataset: {hf_path} ({split})...")
        self.dataset = load_dataset(hf_path, split=split, keep_in_memory=False)
        
        if max_samples:
            self.dataset = self.dataset.select(range(max_samples))
            
        self.size = size
        
        # 1. Input Image: 標準化
        self.transform_image = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # 2. Mask: 只要轉 Tensor (數值保持 0-1)
        self.transform_mask = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.dataset)

    def _render_layer(self, layer_img, w, h, left, top, angle):
        """
        將單一圖層處理：Resize -> Rotate -> 計算貼上位置
        """
        # 1. Resize 到目標寬高
        # 注意：metadata 裡的 w, h 可能是 float，要轉 int
        target_w, target_h = max(1, int(w)), max(1, int(h))
        layer_img = layer_img.resize((target_w, target_h), Image.BILINEAR)
        
        # 2. 處理旋轉 (Crello 角度通常是負的順時針，PIL 是逆時針)
        # expand=True 會讓旋轉後的圖片變大以容納角落，這樣才不會被切掉
        if angle != 0:
            layer_img = layer_img.rotate(-angle, resample=Image.BILINEAR, expand=True)
        
        # 3. 計算貼上的位置 (Corner Case: 旋轉後中心點偏移)
        # Crello 的 left/top 通常指「未旋轉前」的左上角
        # 但 PIL paste 需要的是「旋轉後」圖片的左上角
        # 這裡做一個簡單的中心點對齊校正
        
        # 原始中心點
        cx = left + target_w / 2
        cy = top + target_h / 2
        
        # 旋轉後的新寬高
        new_w, new_h = layer_img.size
        
        # 新的貼上座標 (讓中心點保持不變)
        paste_x = int(cx - new_w / 2)
        paste_y = int(cy - new_h / 2)
        
        return layer_img, paste_x, paste_y

    def __getitem__(self, idx):
        try:
            item = self.dataset[idx]
            layers = item.get('image', [])
            
            # 防呆
            if not isinstance(layers, list) or len(layers) < 2:
                # Dummy Data
                input_img = Image.new('RGB', (self.size, self.size), (128, 128, 128))
                mask_img = Image.new('L', (self.size, self.size), 0)
                return self.transform_image(input_img), self.transform_mask(mask_img)

            # 取得畫布尺寸 (預設 1080)
            canvas_w = item.get('canvas_width', 1080)
            canvas_h = item.get('canvas_height', 1080)
            
            # 取得 Metadata 列表
            lefts = item.get('left', [])
            tops = item.get('top', [])
            widths = item.get('width', [])
            heights = item.get('height', [])
            angles = item.get('angle', [])

            # 隨機選擇深度
            num_layers = len(layers)
            k = random.randint(2, num_layers)
            subset_indices = range(k) # 取前 k 層

            # --- A. 渲染合成圖 (Input) ---
            # 建立全尺寸畫布 (例如 1080x1080)
            canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            
            for i in subset_indices:
                layer = layers[i].convert("RGBA")
                # 呼叫 helper function 處理縮放旋轉
                layer_transformed, px, py = self._render_layer(
                    layer, widths[i], heights[i], lefts[i], tops[i], angles[i]
                )
                # 貼上 (使用 alpha_composite 確保透明度正確疊加)
                # PIL 的 paste 不支援 alpha_composite，所以要用 alpha_composite
                # 但 alpha_composite 要求兩張圖一樣大，所以我們要先貼到一個臨時的全尺寸透明圖層
                temp_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                temp_layer.paste(layer_transformed, (px, py), layer_transformed)
                canvas = Image.alpha_composite(canvas, temp_layer)

            # 墊白底並轉 RGB
            bg = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
            final_composite = Image.alpha_composite(bg, canvas).convert("RGB")
            
            # 最後縮放到模型需要的尺寸 (例如 512x512)
            input_img = final_composite.resize((self.size, self.size), Image.BILINEAR)

            # --- B. 渲染 GT (Top Layer Mask) ---
            # 我們只需要渲染「最上面那一層」
            top_idx = k - 1
            mask_canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            
            top_layer = layers[top_idx].convert("RGBA")
            top_transformed, px, py = self._render_layer(
                top_layer, widths[top_idx], heights[top_idx], lefts[top_idx], tops[top_idx], angles[top_idx]
            )
            
            # 貼到全尺寸畫布
            mask_canvas.paste(top_transformed, (px, py), top_transformed)
            
            # 取 Alpha Channel
            mask_alpha = mask_canvas.split()[-1]
            
            # 縮放 GT 到模型尺寸
            # 注意：這裡用 BILINEAR 縮放後，邊緣會變糊，所以縮放完要再做一次二值化
            mask_img = mask_alpha.resize((self.size, self.size), Image.BILINEAR)

            # 強制二值化
            mask_np = np.array(mask_img)
            mask_np = np.where(mask_np > 127, 255, 0).astype(np.uint8)
            mask_img = Image.fromarray(mask_np, mode='L')

            return self.transform_image(input_img), self.transform_mask(mask_img)

        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            return torch.zeros((3, self.size, self.size)), torch.zeros((1, self.size, self.size))
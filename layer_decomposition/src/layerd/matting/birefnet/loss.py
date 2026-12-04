from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiClassIoULoss(nn.Module):
    """
    IoU Loss for Multi-Class Segmentation.
    Computes (1 - IoU) for each class and averages them.
    Expects raw logits (B, C, H, W) and target indices (B, H, W).
    """
    def __init__(self, num_classes: int = 3, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon

    def forward(self, pred_logits: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
        # 1. Softmax to get probabilities
        pred_probs = F.softmax(pred_logits, dim=1) # [B, C, H, W]
        
        # 2. One-Hot Encode Target
        # target: [B, H, W] -> [B, H, W, C] -> [B, C, H, W]
        target_one_hot = F.one_hot(target_indices, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        # 3. Intersection & Union
        intersection = (pred_probs * target_one_hot).sum(dim=(2, 3)) # [B, C]
        union = (pred_probs + target_one_hot).sum(dim=(2, 3)) - intersection
        
        # 4. IoU
        iou = (intersection + self.epsilon) / (union + self.epsilon)
        
        # 5. Loss = 1 - Mean IoU
        return 1 - iou.mean()

class MultiClassTverskyLoss(nn.Module):
    """
    Tversky Loss for Multi-Class Segmentation.
    Parameters:
        alpha: Weight for False Positives (Punish grabbing background/wrong objects)
        beta: Weight for False Negatives (Punish missing the target)
    
    If alpha=beta=0.5, this is Dice Coefficient (similar to IoU).
    If alpha=0.7, beta=0.3, we punish False Positives harder -> Fixes "Grabbing Element B".
    """
    def __init__(self, num_classes: int = 3, alpha: float = 0.7, beta: float = 0.3, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def forward(self, pred_logits: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
        # 1. Softmax
        pred_probs = F.softmax(pred_logits, dim=1) # [B, C, H, W]
        
        # 2. One-Hot Target
        target_one_hot = F.one_hot(target_indices, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        # 3. True Positives (TP), False Positives (FP), False Negatives (FN)
        # Sum over spatial dims (H, W) -> [B, C]
        tp = (pred_probs * target_one_hot).sum(dim=(2, 3))
        fp = (pred_probs * (1 - target_one_hot)).sum(dim=(2, 3))
        fn = ((1 - pred_probs) * target_one_hot).sum(dim=(2, 3))
        
        # 4. Tversky Index
        tversky = (tp + self.epsilon) / (tp + self.alpha * fp + self.beta * fn + self.epsilon)
        
        # 5. Loss = 1 - Mean Tversky
        return 1 - tversky.mean()

class PixLoss(nn.Module):
    """
    Pixel loss supporting Weighted CE and Multi-Class IoU.
    """
    # [FIX] Added class_weights parameter here
    def __init__(self, lambdas_pix_last: dict[str, float], class_weights: list[float] = None) -> None:
        super().__init__()
        self.lambdas_pix_last = lambdas_pix_last
        self.criterions_last: dict[str, nn.Module] = {}
        
        # --- 1. Cross Entropy with Class Weights ---
        # If class_weights provided (e.g. [1.0, 10.0, 10.0]), use them to fight imbalance
        weight_tensor = None
        if class_weights is not None:
            # We create the tensor but don't move to device yet (handled in forward)
            weight_tensor = torch.tensor(class_weights).float()
            
        if "ce" in self.lambdas_pix_last and self.lambdas_pix_last["ce"] > 0:
            self.criterions_last["ce"] = nn.CrossEntropyLoss(
                weight=weight_tensor, 
                ignore_index=255
            )
        
        # --- 2. Multi-Class IoU ---
        if "iou" in self.lambdas_pix_last and self.lambdas_pix_last["iou"] > 0:
            self.criterions_last["iou"] = MultiClassIoULoss(num_classes=3)

        # Legacy/Binary losses
        if "bce" in self.lambdas_pix_last and self.lambdas_pix_last["bce"]:
            self.criterions_last["bce"] = nn.BCELoss()
        if "ssim" in self.lambdas_pix_last and self.lambdas_pix_last["ssim"]:
            self.criterions_last["ssim"] = SSIMLoss()
        if "mae" in self.lambdas_pix_last and self.lambdas_pix_last["mae"]:
            self.criterions_last["mae"] = nn.L1Loss()
        if "mse" in self.lambdas_pix_last and self.lambdas_pix_last["mse"]:
            self.criterions_last["mse"] = nn.MSELoss()

    def forward(self, scaled_preds: list[torch.Tensor], gt: torch.Tensor, reduce: bool = True) -> torch.Tensor | dict[str, torch.Tensor]:
        loss_dict = {}
        
        # Prepare Target
        target = gt
        if target.dim() == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        target = target.long()

        for i, pred_lvl in enumerate(scaled_preds):
            # Resize
            if pred_lvl.shape[-2:] != target.shape[-2:]:
                pred_lvl = F.interpolate(pred_lvl, size=target.shape[-2:], mode="bilinear", align_corners=True)
            
            for criterion_name, criterion in self.criterions_last.items():
                # Handle Device for Weights (Hack for CE weights)
                if criterion_name == "ce" and criterion.weight is not None:
                    if criterion.weight.device != pred_lvl.device:
                        criterion.weight = criterion.weight.to(pred_lvl.device)

                loss_val = 0.0
                if criterion_name in ["ce", "iou"]:
                    loss_val = criterion(pred_lvl, target)
                else:
                    loss_val = criterion(pred_lvl.sigmoid(), gt) # Legacy fallback

                loss_dict[f"{criterion_name}_{i}"] = loss_val * self.lambdas_pix_last[criterion_name]
                
        return loss_dict if not reduce else sum(loss_dict.values())

class SSIMLoss(nn.Module):
    # Keep existing implementation
    def __init__(self, window_size: int = 11, size_average: bool = True) -> None:
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        # Standard SSIM logic...
        (_, channel, _, _) = img1.size()
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel
        return 1 - (1 + _ssim(img1, img2, window, self.window_size, channel, self.size_average)) / 2

# ... (Include the rest of the helper functions: gaussian, create_window, _ssim, SSIM) ...
from math import exp
from torch.autograd import Variable

def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    gauss = torch.Tensor([exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size: int, channel: int) -> torch.Tensor:
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1 = 0.01**2
    C2 = 0.03**2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1)

LOSS_REGISTRY = {
    "IoULoss": MultiClassTverskyLoss,
    "PixLoss": PixLoss,
    "SSIMLoss": SSIMLoss,
}

def build_loss(name: str, **params: Any) -> nn.Module:
    if name in LOSS_REGISTRY:
        return LOSS_REGISTRY[name](**params)
    elif hasattr(torch.nn, name):
        return getattr(torch.nn, name)(**params)
    else:
        raise ValueError(f"{name} is not defined as a loss function.")

def build_loss_cfg(cfg: Any) -> nn.Module:
    return build_loss(cfg.name, **cfg.params)
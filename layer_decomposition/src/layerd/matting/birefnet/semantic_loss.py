import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticPixLoss(nn.Module):
    """
    Semantic Loss for Multi-Class Layer Decomposition.
    Replaces standard Binary Loss.
    """
    def __init__(self, lambdas_pix_last: dict[str, float] = None) -> None:
        super().__init__()
        # Default lambda if None provided
        self.lambdas = lambdas_pix_last if lambdas_pix_last is not None else {"ce": 1.0}
        
        # Primary Loss: Cross Entropy
        # ignore_index=255 allows us to mask out uncertain regions if needed
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=255)

    def forward(
        self, scaled_preds: list[torch.Tensor], gt: torch.Tensor, reduce: bool = True
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        
        loss_dict = {}
        
        # BiRefNet outputs multi-scale predictions. We supervise all of them.
        for i, pred in enumerate(scaled_preds):
            # 1. Resize Prediction to match GT spatial size
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = F.interpolate(
                    pred, 
                    size=gt.shape[-2:], 
                    mode="bilinear", 
                    align_corners=True
                )
            
            # 2. Prepare GT
            # TARGET FIX: Squeeze channel dimension if present
            # [B, 1, H, W] -> [B, H, W] for CrossEntropyLoss
            target = gt
            if target.dim() == 4 and target.shape[1] == 1:
                target = target.squeeze(1)
            
            # Calculate Cross Entropy
            # self.ce_loss expects (Input: [B, C, H, W], Target: [B, H, W])
            ce_val = self.ce_loss(pred, target.long())
            
            loss_dict[f"ce_{i}"] = ce_val * self.lambdas.get("ce", 1.0)

        if reduce:
            return sum(loss_dict.values())
        else:
            return loss_dict

# Factory to build this loss
def build_loss_cfg(cfg):
    return SemanticPixLoss(cfg.params.lambdas_pix_last)
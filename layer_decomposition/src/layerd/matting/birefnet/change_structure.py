import logging
import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForImageSegmentation


# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="timm.models.layers")
warnings.filterwarnings("ignore", category=FutureWarning, module="timm.models.registry")

logger = logging.getLogger(__name__)


def build_birefnet(card: str = "cyberagent/layerd-birefnet", num_classes: int = 1, **params: Any) -> nn.Module:
    """
    Builds BiRefNet and modifies ALL prediction heads for multi-class segmentation.
    """
    print(f"LOADING BiRefNet from {card}...")
    model = AutoModelForImageSegmentation.from_pretrained(card, trust_remote_code=True, **params)
    
    if num_classes > 1:
        print(f"MODIFYING BiRefNet heads for {num_classes} classes...")
        
        if hasattr(model, 'config'):
            if not hasattr(model.config, 'id2label') or model.config.id2label is None:
                model.config.id2label = {i: f"LABEL_{i}" for i in range(num_classes)}
            if not hasattr(model.config, 'label2id') or model.config.label2id is None:
                model.config.label2id = {f"LABEL_{i}": i for i in range(num_classes)}
            model.config.num_labels = num_classes
            if isinstance(model.config, object) and not isinstance(model.config, dict):
                try:
                    setattr(model.config, 'num_classes', num_classes)
                except Exception:
                    pass

        decoder = getattr(model, 'decoder', None)
        if decoder is None:
            print("ERROR: Could not find 'decoder' module in model!")
            return model

        # Replace main, multi-scale supervision, and gradient-guided prediction heads
        target_names = [
            'conv_out1',
            'conv_ms_spvn_4',
            'conv_ms_spvn_3',
            'conv_ms_spvn_2',
            'gdt_convs_pred_4',
            'gdt_convs_pred_3',
            'gdt_convs_pred_2',
        ]

        replaced_count = 0
        for name, module in decoder.named_children():
            if name in target_names:
                if isinstance(module, nn.Sequential):
                    for i, layer in enumerate(module):
                        if isinstance(layer, nn.Conv2d) and layer.out_channels == 1:
                            _replace_conv(module, i, layer, num_classes)
                            replaced_count += 1
                            print(f"   -> Replaced {name}.{i}")
                elif isinstance(module, nn.Conv2d) and module.out_channels == 1:
                    new_conv = _create_new_conv(module, num_classes)
                    setattr(decoder, name, new_conv)
                    replaced_count += 1
                    print(f"   -> Replaced {name}")

        if replaced_count == 0:
            print("WARNING: No heads replaced! Check if layer names match birefnet.py.")
        else:
            print(f"SUCCESS: Replaced {replaced_count} layers.")
            _verify_model(model, num_classes)

    return model

def _create_new_conv(old_conv, out_channels):
    new_conv = nn.Conv2d(
        in_channels=old_conv.in_channels,
        out_channels=out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None)
    )
    nn.init.xavier_uniform_(new_conv.weight)
    if new_conv.bias is not None:
        nn.init.constant_(new_conv.bias, 0)
    return new_conv

def _replace_conv(container, index, old_conv, out_channels):
    container[index] = _create_new_conv(old_conv, out_channels)

def _verify_model(model, num_classes):
    print("Verifying model output...")
    dummy = torch.randn(1, 3, 512, 512)
    try:
        outs = model(dummy)
        # Handle BiRefNet's complex return type
        # It might return list, tuple, or (list, list) if training=True
        
        main_pred = None
        
        # Logic to unwrap BiRefNet output
        if isinstance(outs, (list, tuple)):
            # Usually the first element is the prediction list [p4, p3, p2, p1]
            # or it's [preds, gdt_preds]
            first_item = outs[0]
            if isinstance(first_item, (list, tuple)):
                 # Recursive unwrap
                 main_pred = first_item[-1] # Usually the last one is the largest scale
            elif hasattr(first_item, 'shape'):
                 main_pred = outs[-1] # Last element in list is usually p1 (full res)

        if main_pred is not None:
            print(f"   -> Output Shape: {main_pred.shape}")
            if main_pred.shape[1] == num_classes:
                print("   -> VERIFICATION PASSED.")
            else:
                print(f"   -> FAILED: Expected {num_classes}, got {main_pred.shape[1]}")
        else:
             print("   -> Could not determine main prediction tensor structure.")
             
    except Exception as e:
        print(f"   -> Verification Error: {e}")


if __name__ == "__main__":
    model = build_birefnet(num_classes=3)
    print("Updated model structure:")
    print(model)
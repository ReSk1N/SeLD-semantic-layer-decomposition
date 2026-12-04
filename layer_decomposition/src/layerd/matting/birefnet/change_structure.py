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
        
        # 1. Update Config safely
        if hasattr(model, 'config'):
            # Fix for AttributeError: 'Config' object has no attribute 'id2label'
            # BiRefNetConfig might not initialize these by default
            if not hasattr(model.config, 'id2label') or model.config.id2label is None:
                model.config.id2label = {i: f"LABEL_{i}" for i in range(num_classes)}
            
            if not hasattr(model.config, 'label2id') or model.config.label2id is None:
                model.config.label2id = {f"LABEL_{i}": i for i in range(num_classes)}
                
            model.config.num_labels = num_classes

            # Also update the internal Config object if it exists (BiRefNet has self.config)
            # Based on birefnet.py, the model has a 'self.config' attribute which is an instance of Config()
            # This is SEPARATE from model.config (PretrainedConfig). We might need to check both.
            if hasattr(model, 'config') and isinstance(model.config, object) and not isinstance(model.config, dict):
                 # Try to set it on the internal config if it allows dynamic attributes
                 try:
                     setattr(model.config, 'num_classes', num_classes)
                 except:
                     pass

        # 2. TARGETED SURGERY based on birefnet.py analysis
        # We need to change:
        # - decoder.conv_out1 (The main output)
        # - decoder.conv_ms_spvn_X (Multi-scale supervision)
        # - decoder.gdt_convs_pred_X (Gradient-guided supervision)
        
        # Find the decoder
        decoder = getattr(model, 'decoder', None)
        if decoder is None:
             print("ERROR: Could not find 'decoder' module in model!")
             return model

        # Scan for specific named layers we know exist from birefnet.py
        target_names = [
            'conv_out1',          # Main output
            'conv_ms_spvn_4',     # Aux output 4
            'conv_ms_spvn_3',     # Aux output 3
            'conv_ms_spvn_2',     # Aux output 2
            'gdt_convs_pred_4',   # Refined output 4
            'gdt_convs_pred_3',   # Refined output 3
            'gdt_convs_pred_2',   # Refined output 2
        ]

        replaced_count = 0
        
        for name, module in decoder.named_children():
            # Check if this module is one of our targets
            if name in target_names:
                # Case A: It's a Sequential (like conv_out1 or gdt_convs_pred)
                if isinstance(module, nn.Sequential):
                    for i, layer in enumerate(module):
                        if isinstance(layer, nn.Conv2d) and layer.out_channels == 1:
                            _replace_conv(module, i, layer, num_classes)
                            replaced_count += 1
                            print(f"   -> Replaced {name}.{i}")
                            
                # Case B: It's a direct Conv2d (like conv_ms_spvn)
                elif isinstance(module, nn.Conv2d) and module.out_channels == 1:
                    # We can't replace 'module' directly because we need to set the attribute on the parent
                    # So we construct a new one and set it on 'decoder'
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
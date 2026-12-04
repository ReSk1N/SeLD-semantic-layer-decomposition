import datetime
import logging
import os
import os.path as osp
import pprint
from typing import Any, cast

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import numpy as np
from PIL import Image
from torchvision.utils import make_grid
from torchvision import transforms
from omegaconf import OmegaConf, open_dict # Added open_dict
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from layerd.evaluation import build_metrics_cfg
from layerd.utils import read_json, save_json, save_yaml, set_seed

# Import your custom modules
from .semantic_dataset import SemanticLayerDataset 
from .change_structure import build_birefnet

from layerd.matting.birefnet import build_dataloader_cfg
from layerd.matting.birefnet.loss import PixLoss, build_loss_cfg

logger = logging.getLogger(__name__)

# =========== Freeze BN ===========
def freeze_bn(model):
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
# ====================================

# =========== Robust Loading Helper ===========
def load_robust_weights(model, path):
    logger.info(f"Loading weights from: {path}")
    state_dict = None
    
    # 1. Load File
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
            state_dict = load_file(path, device="cpu")
        except ImportError:
            raise ImportError("Please install safetensors: pip install safetensors")
    else:
        # Fallback for .pth / .bin
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        except Exception:
            checkpoint = torch.load(path, map_location='cpu')
            
        state_dict = checkpoint.get('model_state_dict', checkpoint)

    # 2. Key Remapping (The "Complicated" Thing)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "").replace("_orig_mod.", "")
        
        # Remap squeeze_0 -> squeeze_module.0
        if name.startswith("squeeze_0."):
            name = name.replace("squeeze_0.", "squeeze_module.0.")
        
        # Remap decoder.squeeze_module -> squeeze_module
        if name.startswith("decoder.squeeze_module"):
             name = name.replace("decoder.squeeze_module", "squeeze_module")
             
        new_state_dict[name] = v

    # 3. Load into Model
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    
    if missing:
        # Filter out non-critical missing keys if necessary
        logger.warning(f"Missing keys: {len(missing)} (e.g. {missing[:3]})")
    if unexpected:
        logger.warning(f"Unexpected keys: {len(unexpected)}")
        
    logger.info("Robust loading complete.")
# ===============================================

# =========== Visualization Helper ===========
def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(tensor.device)
    return tensor * std + mean

def colorize_mask(mask, num_classes=3):
    colors = torch.tensor([
        [0, 0, 0],       # BG: Black
        [255, 0, 0],     # SVG: Red
        [0, 0, 255]      # Img: Blue
    ]).float().to(mask.device)
    mask_colored = colors[mask.long()]
    return mask_colored.permute(2, 0, 1) / 255.0

def save_debug_images(model, loader, device, epoch, out_dir, writer=None, max_imgs=4):
    model.eval()
    with torch.no_grad():
        try:
            images, targets = next(iter(loader))
        except StopIteration:
            return
            
        images = images[:max_imgs].to(device)
        targets = targets[:max_imgs].to(device)
        if targets.dim() == 4: targets = targets.squeeze(1)

        preds = model(images)
        if isinstance(preds, (list, tuple)):
            preds = preds[0][-1] if isinstance(preds[0], (list, tuple)) else preds[-1]
        
        pred_masks = torch.argmax(preds, dim=1)

        vis_list = []
        vis_list.extend([denormalize(img.unsqueeze(0)).squeeze(0) for img in images])
        vis_list.extend([colorize_mask(t) for t in targets])
        vis_list.extend([colorize_mask(p) for p in pred_masks])

        grid = make_grid(vis_list, nrow=len(images), padding=2, normalize=False)
        
        os.makedirs(osp.join(out_dir, "debug_vis"), exist_ok=True)
        save_path = osp.join(out_dir, "debug_vis", f"epoch_{epoch:03d}.png")
        
        ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
        im = Image.fromarray(ndarr)
        im.save(save_path)
        
        if writer:
            writer.add_image("Debug/Samples", grid, epoch)
            
    model.train()
# ===============================================

def all_reduce_mean(x: torch.Tensor) -> torch.Tensor:
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM)
        x /= torch.distributed.get_world_size()
    return x

def _step_batch(model, batch, loss_fns, optimizer, metric_fns=None, is_train=True, out_ref=False, device="cpu", accelerator=None):
    if accelerator is not None:
        inputs, gts = batch[0], batch[1]
    else:
        inputs, gts = batch[0].to(device), batch[1].to(device)
    
    scaled_preds = model(inputs)[0] if is_train else model(inputs)
    if isinstance(scaled_preds, tuple) and len(scaled_preds) == 2:
         _, scaled_preds = scaled_preds

    loss_dict = loss_fns["pix_loss"](scaled_preds, gts, reduce=False)
    loss = sum(loss_dict.values())
    
    if is_train:
        optimizer.zero_grad()
        if accelerator is not None:
            loss = loss / accelerator.gradient_accumulation_steps
            accelerator.backward(loss)
        else:
            loss.backward()
        optimizer.step()
        
    res = {"loss": all_reduce_mean(loss).item()}
    res.update({key: all_reduce_mean(value).item() for key, value in loss_dict.items()})
    return res

def train_epoch(model, data_loader, loss_fns, optimizer, metric_fns, epoch, writer, out_ref, device, accelerator=None):
    model.train()
    
    metrics_list = []
    device = device if isinstance(device, torch.device) else torch.device(device)
    rank = 0 if getattr(device, "index", None) is None else device.index
    
    with tqdm(data_loader, total=len(data_loader), desc=f"Training ({device})", ncols=0, disable=rank != 0) as pbar:
        for i, batch in enumerate(pbar):
            res_batch = _step_batch(model, batch, loss_fns, optimizer, metric_fns, is_train=True, out_ref=out_ref, device=device, accelerator=accelerator)
            metrics_list.append(res_batch)
            current_loss = res_batch.get("loss", 0.0)
            pbar.set_postfix(loss=f"{current_loss:.4f}")
            
            if writer and rank == 0:
                global_step = (epoch - 1) * len(data_loader) + i
                writer.add_scalar("Train/Step_Loss", current_loss, global_step)

    metrics_avg = {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in metrics_list[0].keys()}
    return metrics_avg

def test_epoch(model, data_loader, loss_fns, optimizer, metric_fns, out_ref, device, accelerator=None):
    model.eval()
    metrics_list = []
    device = device if isinstance(device, torch.device) else torch.device(device)
    rank = 0 if getattr(device, "index", None) is None else device.index
    
    with torch.no_grad():
        for batch in tqdm(data_loader, total=len(data_loader), desc=f"Validation ({device})", ncols=0, disable=rank != 0):
            res_batch = _step_batch(model, batch, loss_fns, optimizer, metric_fns, is_train=False, out_ref=out_ref, device=device, accelerator=accelerator)
            metrics_list.append(res_batch)
    
    metrics_avg = {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in metrics_list[0].keys()}
    return metrics_avg

def save_all_states(model, optimizer, scheduler, out_dir, suffix):
    """Fallback manual saving for non-accelerate usage."""
    weight = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    torch.save(weight, os.path.join(out_dir, f"model_{suffix}.pth"))
    torch.save(optimizer.state_dict(), os.path.join(out_dir, f"optimizer_{suffix}.pth"))
    torch.save(scheduler.state_dict(), os.path.join(out_dir, f"lr_scheduler_{suffix}.pth"))
    logger.info(f"Saved states to {out_dir}")

def build_optimizer(model, optimizer_cfg):
    if hasattr(optim, optimizer_cfg.name):
        return getattr(optim, optimizer_cfg.name)(model.parameters(), **optimizer_cfg.params)
    raise NotImplementedError(f"{optimizer_cfg.name} not implemented")

def build_scheduler(optimizer, scheduler_cfg):
    if scheduler_cfg.name == "off":
        return lr_scheduler.StepLR(optimizer, step_size=10, gamma=1)
    elif hasattr(lr_scheduler, scheduler_cfg.name):
        return getattr(lr_scheduler, scheduler_cfg.name)(optimizer, **scheduler_cfg.params)
    raise NotImplementedError(f"{scheduler_cfg.name} not implemented")

def train(cfg: Any) -> None:
    set_seed(cfg.seed)
    accelerator = None
    distributed = cfg.dist
    
    if cfg.use_accelerate:
        from accelerate import Accelerator
        accelerator = Accelerator(
            mixed_precision=cfg.mixed_precision,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        )
        distributed = False

    if distributed:
        init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600 * 10))
        device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
        is_main_process = int(os.environ["LOCAL_RANK"]) == 0
    else:
        device = torch.device(cfg.device) if isinstance(cfg.device, str) else cfg.device
        is_main_process = int(os.environ.get("LOCAL_RANK", 0)) == 0 if cfg.use_accelerate else True
    
    writer = None
    if is_main_process:
        log_dir = osp.join(cfg.out_dir, "logs")
        writer = SummaryWriter(log_dir=log_dir)
        cfg_dict = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
        os.makedirs(cfg.out_dir, exist_ok=True)
        save_yaml(cfg_dict, osp.join(cfg.out_dir, "config.yaml"))
        logger.info(f"Start training with config:\n{pprint.pformat(cfg_dict, indent=2)}")

    # Model
    model = build_birefnet(cfg.model.card, num_classes=3, **cfg.model.params)

    # Optional manual checkpoint loading via RESUME_CHECKPOINT env var
    checkpoint_path = os.environ.get("RESUME_CHECKPOINT", "")
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Manually loading weights from {checkpoint_path}")
        load_robust_weights(model, checkpoint_path)
    elif checkpoint_path:
        logger.warning(f"Could not find weights at {checkpoint_path}")

    # Optimizer & Scheduler
    if cfg.compile:
        model = cast(nn.Module | DDP, torch.compile(model, mode=cfg.compile))

    optimizer = build_optimizer(model, cfg.optimizer)
    scheduler = build_scheduler(optimizer, cfg.scheduler)

    # --- ROBUST RESUME LOGIC ---
    if cfg.resume:
        # 1. Try Accelerate Load (Preferred for Accelerator=True)
        if accelerator:
            # Look for checkpoint folders
            chkpt_dir = os.path.join(cfg.out_dir, "checkpoint_last")
            if os.path.isdir(chkpt_dir):
                logger.info(f"Resuming Accelerator State from {chkpt_dir}")
                # This loads weights, optimizer, and scheduler!
                accelerator.load_state(chkpt_dir)
            else:
                logger.warning(f"Resume requested but {chkpt_dir} not found. Starting from scratch or trying weights-only.")
                # Fallback: Try loading just model weights if full state is missing
                w_path = os.path.join(chkpt_dir, "model.safetensors")
                if os.path.exists(w_path):
                    load_robust_weights(model, w_path)
        else:
            # 2. Try Manual Load (Fallback)
            w_path = os.path.join(cfg.out_dir, "model_last.pth")
            if os.path.exists(w_path):
                load_robust_weights(model, w_path)
                # Try loading optimizers if they exist
                opt_path = os.path.join(cfg.out_dir, "optimizer_last.pth")
                if os.path.exists(opt_path):
                    optimizer.load_state_dict(torch.load(opt_path, map_location="cpu"))
            else:
                logger.warning("Resume requested but model_last.pth not found.")

    if not cfg.use_accelerate:
        model = model.to(device)
        if distributed:
            model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])

    # Dataloader
    if is_main_process: logger.info("Initializing Semantic Layer Dataset...")
    
    HF_PATH = "WalkerHsu/DLCV2025_final_project_piccollage"
    IMG_SIZE = cfg.image_size if hasattr(cfg, 'image_size') else 1024
    BATCH_SIZE = cfg.dataset.train.batch_size
    NUM_WORKERS = cfg.dataset.train.num_workers
    
    train_dataset = SemanticLayerDataset(hf_path=HF_PATH, split="train", image_size=(IMG_SIZE, IMG_SIZE), is_train=True)
    val_dataset = SemanticLayerDataset(hf_path=HF_PATH, split="train", image_size=(IMG_SIZE, IMG_SIZE), max_samples=50, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    if accelerator is not None:
        model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
        device = accelerator.device

    # Loss Config (Updated for IoU and Weights)
    pix_loss_cfg = cfg.loss.pix_loss
    pix_loss_cfg.params.lambdas_pix_last = {
        "ce": 2.0, 
        "iou": 1.0,
        "bce": 0.0, "ssim": 0.0, "mae": 0.0
    }
    with open_dict(pix_loss_cfg.params):
        pix_loss_cfg.params.class_weights = [1.0, 10.0, 10.0]

    pix_loss = cast(PixLoss, build_loss_cfg(pix_loss_cfg))
    gdt_loss = build_loss_cfg(cfg.loss.gdt_loss)
    loss_fns = {"pix_loss": pix_loss, "gdt_loss": gdt_loss}

    metric_fns = build_metrics_cfg(cfg.metrics)
    all_metrics: list[dict[str, Any]] = []
    epoch_start = 1
    
    if cfg.resume:
        m_path = os.path.join(cfg.out_dir, "metrics.json")
        if os.path.exists(m_path):
            all_metrics = read_json(m_path)
            epoch_start = max([m["epoch"] for m in all_metrics]) + 1

    if is_main_process:
        logger.info(f"Starting training from epoch {epoch_start}")

    for epoch in range(epoch_start, cfg.epochs + 1):
        res_train = train_epoch(model, train_loader, loss_fns, optimizer, metric_fns, epoch, writer, out_ref=False, device=device, accelerator=accelerator)
        
        if epoch % cfg.valid_step == 0:
            res_val = test_epoch(model, val_loader, loss_fns, optimizer, metric_fns, out_ref=False, device=device, accelerator=accelerator)
            
        if is_main_process:
            all_metrics.append({"epoch": epoch, **res_train, **res_val})
            save_json(all_metrics, os.path.join(cfg.out_dir, "metrics.json"))
            writer.add_scalar("Train/Epoch_Loss", res_train["loss"], epoch)
            if res_val: writer.add_scalar("Val/Epoch_Loss", res_val["loss"], epoch)

            if epoch % cfg.valid_step == 0:
                logger.info(f"Saving debug visualization for epoch {epoch}...")
                save_debug_images(
                    model.module if isinstance(model, DDP) else model, 
                    val_loader, device, epoch, cfg.out_dir, writer
                )

        if accelerator: accelerator.wait_for_everyone() 
        
        # --- FIX: Save Full State (Optim+Model) ---
        if epoch % cfg.save_step == 0:
            save_dir = os.path.join(cfg.out_dir, f"checkpoint_epoch_{epoch:03}")
            os.makedirs(save_dir, exist_ok=True)
            if accelerator: 
                accelerator.save_state(save_dir) # SAVES EVERYTHING
            else: 
                save_all_states(model, optimizer, scheduler, cfg.out_dir, f"epoch_{epoch:03}")
            if is_main_process: logger.info(f"Saved Checkpoint to {save_dir}")
            
        save_dir_last = os.path.join(cfg.out_dir, "checkpoint_last")
        os.makedirs(save_dir_last, exist_ok=True)
        if accelerator: 
            accelerator.save_state(save_dir_last) # SAVES EVERYTHING
        else: 
            save_all_states(model, optimizer, scheduler, cfg.out_dir, "last")
        if is_main_process: logger.info(f"Saved Checkpoint to {save_dir_last}")

    if distributed: destroy_process_group()
    if writer: writer.close()

if __name__ == "__main__":
    train()
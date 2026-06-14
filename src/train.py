"""Training script for the ResNet50 + SwinV2 hybrid defect-detection model.

Usage:
    python -m src.train
"""

import copy
import math
from typing import Tuple

import torch
import torch.nn as nn

from .config import Config
from .dataset import build_dataloaders
from .model import ResNet50SwinV2Classifier


def make_warmup_cosine_scheduler(optimizer, warmup_epochs: int, total_epochs: int, steps_per_epoch: int):
    """Linear warmup followed by cosine decay, stepped once per training batch."""
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device) -> Tuple[float, float]:
    model.eval()
    running_loss, running_correct, n_samples = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)
        running_loss += loss.item() * images.size(0)
        running_correct += (logits.argmax(1) == labels).sum().item()
        n_samples += images.size(0)
    return running_loss / n_samples, running_correct / n_samples


def train_model(cfg: Config):
    torch.manual_seed(cfg.seed)
    train_loader, val_loader, class_names = build_dataloaders(cfg)
    print(f"Classes: {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = ResNet50SwinV2Classifier(cfg, pretrained=True).to(cfg.device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.trainable_param_groups(cfg.base_lr, cfg.backbone_lr),
        weight_decay=cfg.weight_decay,
    )
    scheduler = make_warmup_cosine_scheduler(optimizer, cfg.warmup_epochs, cfg.epochs, len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.device == "cuda"))

    best_val_acc = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(cfg.epochs):
        # ---- Train ----
        model.train()
        running_loss, running_correct, n_samples = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(cfg.device, non_blocking=True)
            labels = labels.to(cfg.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.device == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (logits.argmax(1) == labels).sum().item()
            n_samples += images.size(0)

        train_loss = running_loss / n_samples
        train_acc = running_correct / n_samples

        # ---- Validate ----
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, cfg.device)

        print(f"Epoch {epoch+1:02d}/{cfg.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"lr={optimizer.param_groups[-1]['lr']:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            torch.save(
                {"model_state_dict": best_state, "class_names": class_names},
                cfg.ckpt_path,
            )
            print(f"  -> New best val_acc={best_val_acc:.4f}, checkpoint saved to {cfg.ckpt_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch+1} "
                      f"(no improvement for {cfg.early_stop_patience} epochs).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, class_names


if __name__ == "__main__":
    cfg = Config()
    train_model(cfg)

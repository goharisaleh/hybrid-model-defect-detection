"""Dataset and dataloader utilities.

Expects an ImageFolder-style directory layout:
    data_dir/
        class_a/*.png
        class_b/*.png
        class_c/*.png
        class_d/*.png
"""

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import Config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Builds train/val loaders from an ImageFolder-style directory,
    using a deterministic random split (equivalent to Keras' validation_split)."""
    full_train_ds = datasets.ImageFolder(cfg.data_dir, transform=build_transforms(cfg.img_size, train=True))
    full_val_ds = datasets.ImageFolder(cfg.data_dir, transform=build_transforms(cfg.img_size, train=False))

    class_names = full_train_ds.classes
    n_total = len(full_train_ds)
    n_val = int(n_total * cfg.val_split)
    n_train = n_total - n_val

    g = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_ds = torch.utils.data.Subset(full_train_ds, train_idx)
    val_ds = torch.utils.data.Subset(full_val_ds, val_idx)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    return train_loader, val_loader, class_names

"""Evaluation script: loads a trained checkpoint and reports performance on a test set.

Usage:
    python -m src.evaluate
"""

from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from .config import Config
from .dataset import build_transforms
from .model import ResNet50SwinV2Classifier


@torch.no_grad()
def evaluate_test_set(model: ResNet50SwinV2Classifier, cfg: Config, class_names: List[str]):
    test_transform = build_transforms(cfg.img_size, train=False)
    test_ds = datasets.ImageFolder(cfg.test_dir, transform=test_transform)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model.eval()
    all_preds, all_labels = [], []
    for images, labels in test_loader:
        images = images.to(cfg.device)
        logits = model(images)
        preds = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    conf_matrix = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.show()

    print(classification_report(all_labels, all_preds, target_names=class_names))


def load_model_from_checkpoint(cfg: Config) -> ResNet50SwinV2Classifier:
    checkpoint = torch.load(cfg.ckpt_path, map_location=cfg.device)
    class_names = checkpoint["class_names"]
    cfg.num_classes = len(class_names)

    model = ResNet50SwinV2Classifier(cfg, pretrained=False).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, class_names


if __name__ == "__main__":
    cfg = Config()
    model, class_names = load_model_from_checkpoint(cfg)
    evaluate_test_set(model, cfg, class_names)

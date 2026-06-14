"""Hybrid model: ResNet50 backbone + SwinV2 head, for defect classification."""

from typing import List

import torch
import torch.nn as nn
from torchvision import models

from .swin_v2 import SwinV2Head
from .config import Config


class ResNet50SwinV2Classifier(nn.Module):
    """
    Input (B, 3, 224, 224)
        -> ResNet50 stem + 4 residual stages -> (B, 2048, 7, 7)
        -> 1x1 conv projection -> (B, embed_dim, 7, 7)
        -> SwinV2 block(s) (scaled cosine attention + log-spaced relative position bias)
        -> Global average pool -> Linear -> num_classes logits
    """

    def __init__(self, cfg: Config, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Drop avgpool + fc; keep conv stem + 4 residual stages -> (B, 2048, 7, 7) for 224x224 input
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        backbone_out_channels = 2048
        feat_res = cfg.img_size // 32  # 224 -> 7
        input_resolution = (feat_res, feat_res)

        self.head = SwinV2Head(
            in_channels=backbone_out_channels,
            embed_dim=cfg.embed_dim,
            input_resolution=input_resolution,
            depths=cfg.head_depths,
            num_heads=cfg.head_num_heads,
            window_size=min(cfg.window_size, feat_res),
            num_classes=cfg.num_classes,
            mlp_ratio=cfg.mlp_ratio,
            drop_path_rate=cfg.drop_path_rate,
            attn_drop=cfg.attn_drop,
            proj_drop=cfg.proj_drop,
        )

        self._freeze_backbone(cfg.unfreeze_last_n)

    def _freeze_backbone(self, unfreeze_last_n: int):
        """Freezes all backbone layers except the last `unfreeze_last_n` children
        (e.g. layer3, layer4) for fine-tuning."""
        children = list(self.backbone.children())
        cutoff = len(children) - unfreeze_last_n
        for i, module in enumerate(children):
            requires_grad = i >= cutoff
            for p in module.parameters():
                p.requires_grad = requires_grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)          # (B, 2048, 7, 7)
        logits = self.head(feats)         # (B, num_classes)
        return logits

    def trainable_param_groups(self, head_lr: float, backbone_lr: float) -> List[dict]:
        """Splits parameters into backbone (lower LR) and head (higher LR) groups."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups

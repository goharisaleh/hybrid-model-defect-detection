"""Central configuration for the Hybrid Model (ResNet50 + SwinV2) defect detector."""

import torch


class Config:
    # --- Paths (EDIT THESE to point at your private dataset) ---
    data_dir = "/path/to/your/train_dataset"   # expects: data_dir/<class_name>/*.png (ImageFolder layout)
    test_dir = "/path/to/your/test_dataset"    # same layout, used for final evaluation
    ckpt_path = "checkpoints/resnet50_swinv2_best.pt"

    # --- Data ---
    img_size = 224
    batch_size = 64
    num_workers = 4
    val_split = 0.2
    seed = 1024

    num_classes = 4

    # --- SwinV2 head ---
    embed_dim = 256          # channels after 1x1 projection from ResNet50's 2048
    head_depths = (2,)       # number of SwinV2 blocks per stage
    head_num_heads = (8,)
    window_size = 7          # equals ResNet50's 7x7 output -> global attention
    mlp_ratio = 4.0
    drop_path_rate = 0.1
    attn_drop = 0.0
    proj_drop = 0.1

    # --- Training ---
    epochs = 30
    base_lr = 3e-4
    backbone_lr = 3e-5       # smaller LR for the unfrozen backbone layers
    weight_decay = 0.05
    warmup_epochs = 3
    label_smoothing = 0.1
    grad_clip_norm = 1.0
    early_stop_patience = 10

    # --- Backbone freezing ---
    # ResNet50 children: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4
    # Only the last `unfreeze_last_n` children are trainable (e.g. 2 -> layer3, layer4).
    unfreeze_last_n = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"

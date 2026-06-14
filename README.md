# Hybrid Model: ResNet50 + SwinV2 for Defect Detection

A PyTorch image classifier combining a **ResNet50 backbone** with a **Swin Transformer V2 (SwinV2) head**
(scaled cosine attention + log-spaced continuous relative position bias), for 4-class defect detection.

> **Note:** This repo contains code only. The dataset is private — point `data_dir` / `test_dir`
> in `src/config.py` at your own local dataset folders.

## 1. Folder structure

```
hybrid-model-defect-detection/
├── src/
│   ├── config.py     # all settings (paths, hyperparameters)
│   ├── dataset.py     # dataloaders (ImageFolder-style)
│   ├── swin_v2.py     # SwinV2 attention/block/head, from scratch
│   ├── model.py        # ResNet50 backbone + SwinV2 head
│   ├── train.py        # training loop (AMP, cosine LR, early stopping)
│   └── evaluate.py     # confusion matrix + classification report
├── checkpoints/         # saved model weights (.pt)
├── outputs/             # plots, e.g. confusion_matrix.png
├── requirements.txt
└── README.md
```

## 2. Expected dataset layout

Your data must follow the `ImageFolder` convention — each class in its own subfolder:

```
your_dataset/
├── class_0/
│   ├── img001.png
│   └── ...
├── class_1/
├── class_2/
└── class_3/
```

## 3. Setup

```bash
git clone <your-repo-url>
cd hybrid-model-defect-detection
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Configure

Edit `src/config.py`:

```python
data_dir = "/path/to/your/train_dataset"   # training data (will be split into train/val)
test_dir = "/path/to/your/test_dataset"    # separate held-out test set
ckpt_path = "checkpoints/resnet50_swinv2_best.pt"
num_classes = 4
```

Adjust hyperparameters (`epochs`, `batch_size`, `unfreeze_last_n`, etc.) as needed.

## 5. Train

```bash
python -m src.train
```

This will:
- split your `data_dir` into train/val (80/20 by default)
- fine-tune ResNet50 (last `unfreeze_last_n` stages unfrozen) + SwinV2 head
- use AMP, warmup+cosine LR schedule, gradient clipping, label smoothing
- save the best checkpoint (by val accuracy) to `checkpoints/resnet50_swinv2_best.pt`
- early-stop if validation accuracy stops improving

## 6. Evaluate on test set

```bash
python -m src.evaluate
```

This loads the best checkpoint and reports a confusion matrix (saved to
`outputs/confusion_matrix.png`) and a classification report on `test_dir`.

## 7. Tuning tips

- **Small dataset** → set `unfreeze_last_n = 0` first (train head only), then increase to `1`/`2`.
- **Overfitting** → increase `drop_path_rate`, `proj_drop`, or weight decay.
- **Underfitting** → increase `unfreeze_last_n`, `embed_dim`, or `head_depths`.
- Backbone and head use separate learning rates (`backbone_lr` < `base_lr`) — keep this gap.

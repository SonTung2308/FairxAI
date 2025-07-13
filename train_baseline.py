import os
import argparse
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torchvision import transforms

from utils.dataloader import get_fairface_loader, LABEL_MAPS
from models.resnet_backbone import ResNetBackbone

# ================================
# Baseline Model Definition
# ================================
class BaselineResNet(nn.Module):
    """
    Baseline for race_7c classification:
    - ResNetBackbone as feature extractor
    - Single linear classifier head
    """
    def __init__(self, model_name="resnet50", pretrained_backbone=True, num_classes=7):
        super().__init__()
        self.backbone = ResNetBackbone(model_name=model_name, pretrained=pretrained_backbone)
        self.feat_dim = self.backbone.output_dim
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.feat_dim, num_classes)
        )

    def forward(self, x):
        # x: [B,3,H,W]
        feat = self.backbone(x)            # [B, feat_dim]
        logits = self.classifier(feat)     # [B, num_classes]
        return logits

# ================================
# Training Loop
# ================================
def train_baseline(args):
    # Set device
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    print(f"[INFO] Using device: {device}")

    # Prepare data transformations (match those used by get_fairface_loader internally)
    print("[INFO] Loading training data...")
    train_loader = get_fairface_loader(
        csv_file=args.train_csv,
        label_maps=LABEL_MAPS,
        label_type="race_7c",
        img_root=args.train_img_root,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        train=True
    )
    print(f"[INFO] Training batches: {len(train_loader)}")

    # Initialize model
    model = BaselineResNet(
        model_name=args.backbone_name,
        pretrained_backbone=True,
        num_classes=7
    ).to(device)
    print(f"[INFO] BaselineResNet parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Learning rate scheduler (optional cosine or step)
    if args.use_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr
        )
    else:
        scheduler = None

    # Training
    best_loss = float("inf")
    logs = {
        "epoch": [],
        "train_loss": [],
        "train_acc": []
    }

    print("\n[INFO] Starting baseline training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            images = images.to(device)
            labels = labels.to(device)  # race_7c integer [0..6]

            optimizer.zero_grad()
            logits = model(images)  # [B,7]
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            # Stats
            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        epoch_loss = running_loss / running_total
        epoch_acc = running_correct / running_total

        # Scheduler step
        if scheduler is not None:
            scheduler.step()

        logs["epoch"].append(epoch)
        logs["train_loss"].append(epoch_loss)
        logs["train_acc"].append(epoch_acc)

        print(f"[Epoch {epoch:02d}] Train Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.4f}")

        # Save best model by loss
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.save_dir, "baseline_best.pth"))

    # At end, save final checkpoint
    torch.save(model.state_dict(), os.path.join(args.save_dir, "baseline_final.pth"))
    # Save logs to JSON
    with open(os.path.join(args.save_dir, "baseline_logs.json"), "w") as f:
        json.dump(logs, f, indent=2)
    print(f"\n[INFO] Training complete. Best Loss: {best_loss:.4f}")
    print(f"[INFO] Checkpoints and logs saved to: {args.save_dir}")

# ================================
# Argument Parser
# ================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline ResNet classifier on FairFace race_7c")
    
    parser.add_argument("--train_csv", type=str, default="data/splits/train.csv", help="Path to train CSV (with race_7c labels)")
    parser.add_argument("--train_img_root", type=str, default="data/images/train", help="Root folder for training images")
    parser.add_argument("--backbone_name", type=str, default="resnet50", choices=["resnet34", "resnet50", "resnet152"], help="Which ResNet backbone to use")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum LR for scheduler")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max norm for gradient clipping")
    parser.add_argument("--use_scheduler", action="store_true", help="Enable cosine annealing LR scheduler")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument("--device", type=str, default="auto", help="Device to use: 'cuda', 'cpu', or 'auto'")
    parser.add_argument("--save_dir", type=str, default="checkpoints/baseline", help="Directory to save baseline checkpoints and logs")
    
    return parser.parse_args()

# ================================
# Entry Point
# ================================
if __name__ == "__main__":
    args = parse_args()
    train_baseline(args)

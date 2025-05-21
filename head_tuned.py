import os
import math
import json
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from utils.dataloader import FairFaceDataset, get_transforms
from models.resnet_backbone import ResNetBackbone
from models.classifier_head import MultiHeadClassifier

# === Reproducibility ===
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# === Config ===
config = {
    "img_size": 224,
    "batch_size": 64,
    "num_epochs": 20,
    "lr": 5e-4,
    "grad_clip": 5.0,
    "model_name": "resnet50",
    "save_dir": "checkpoints/debiased",
    "label_type": "race_7c",
    "early_stop_patience": 5,
    # task weights and label smoothing
    "task_weights": {"race":1.0, "gender":0.5, "age":0.5},
    "label_smoothing": 0.1,
    # unfreeze last backbone block for extra fine-tuning
    "unfreeze_backbone_layer4": True,   
}

os.makedirs(config["save_dir"], exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# === Label maps ===
train_df = pd.read_csv("data/splits/train.csv")
def make_label_map(series):
    return {v:i for i,v in enumerate(sorted(series.dropna().unique()))}
label_maps = {
    "race_7c": make_label_map(train_df["race_7c"]),
    "gender": make_label_map(train_df["gender"]),
    "age": make_label_map(train_df["age"]),
}

# === Dataset & DataLoader ===
train_set = FairFaceDataset(
    csv_file="data/splits/train.csv",
    transform=get_transforms(config["img_size"], train=True),
    label_maps=label_maps,
    label_type=config["label_type"]
)
train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True, num_workers=4)

# === Models ===
# load debiased backbone
backbone = ResNetBackbone(config["model_name"], pretrained=False).to(device)
backbone.load_state_dict(torch.load("checkpoints/debiased/debiased_backbone.pth", map_location=device))
# freeze all then optionally unfreeze layer4
for name, p in backbone.named_parameters():
    p.requires_grad = False
    if config["unfreeze_backbone_layer4"] and "layer4" in name:
        p.requires_grad = True
backbone.eval()

# head
head = MultiHeadClassifier(input_dim=backbone.output_dim).to(device)
# optimizer only for head + optionally layer4
params = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())
optimizer = torch.optim.Adam(params, lr=config["lr"])

# === Loss ===
ce_loss = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])

# early stopping
best_loss = float('inf')
epochs_no_improve = 0

# === Training Loop ===
for epoch in range(config["num_epochs"]):
    head.train()
    total_loss = 0.0
    loop = tqdm(train_loader, desc=f"[Epoch {epoch+1}]")

    for images, race_labels in loop:
        images = images.to(device)
        race_labels = race_labels.to(device)

        # extract features
        with torch.no_grad():
            features = backbone(images)

        # forward head
        r_logits, g_logits, a_logits = head(features)

        # prepare labels
        idx = race_labels.cpu().numpy()
        g_labels = torch.tensor([label_maps['gender'][v] for v in train_set.df.loc[idx,'gender']], device=device)
        a_labels = torch.tensor([label_maps['age'][v] for v in train_set.df.loc[idx,'age']], device=device)

        # weighted classification loss
        loss_r = ce_loss(r_logits, race_labels) * config['task_weights']['race']
        loss_g = ce_loss(g_logits, g_labels) * config['task_weights']['gender']
        loss_a = ce_loss(a_logits, a_labels) * config['task_weights']['age']
        loss = loss_r + loss_g + loss_a

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, config['grad_clip'])
        optimizer.step()

        total_loss += loss.item()
        loop.set_postfix({'loss':f"{total_loss:.2f}"})

    print(f"[Epoch {epoch+1}] Total Loss = {total_loss:.4f}")

    # early stopping
    if total_loss < best_loss - 1e-3:
        best_loss = total_loss
        epochs_no_improve = 0
        torch.save(head.state_dict(), os.path.join(config['save_dir'], 'debiased_head.pth'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= config['early_stop_patience']:
            print(f"⏹️ Early stopping at epoch {epoch+1}")
            break

# save final
torch.save(head.state_dict(), os.path.join(config['save_dir'], 'debiased_head.pth'))
print(f"\nHead fine-tuned saved to: {config['save_dir']}")
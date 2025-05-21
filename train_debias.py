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
from models.adversary import AdversarialBranch

# Reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# --- Config ---
config = {
    "img_size": 224,
    "batch_size": 64,
    "num_epochs": 30,
    "warmup_epochs": 7,
    "lambda_max": 0.001,
    "lr": 1e-4,
    "grad_clip": 5.0,
    "model_name": "resnet50",
    "save_dir": "checkpoints/debiased_v2",
    "label_type": "race_7c",
    # weight for each classification loss
    "task_weights": {"race": 1.0, "gender": 0.5, "age": 0.5},
    # early stopping patience
    "early_stop_patience": 5
}

os.makedirs(config["save_dir"], exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Label maps ---
train_df = pd.read_csv("data/splits/train.csv")
def make_label_map(series):
    return {v: i for i, v in enumerate(sorted(series.dropna().unique()))}
label_maps = {
    "race_7c": make_label_map(train_df["race_7c"]),
    "gender": make_label_map(train_df["gender"]),
    "age": make_label_map(train_df["age"]),
}

# --- Dataset & Dataloader ---
train_set = FairFaceDataset(
    csv_file="data/splits/train.csv",
    transform=get_transforms(config["img_size"], train=True),
    label_maps=label_maps,
    label_type=config["label_type"]
)
train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True, num_workers=4)

# --- Models ---
backbone = ResNetBackbone(config["model_name"], pretrained=True).to(device)
# freeze all backbone
for p in backbone.parameters(): p.requires_grad = False
# unfreeze last block for fine-tuning
for name, p in backbone.named_parameters():
    if "layer4" in name:
        p.requires_grad = True

head = MultiHeadClassifier(input_dim=backbone.output_dim).to(device)
adv = AdversarialBranch(input_dim=backbone.output_dim, num_classes=len(label_maps["race_7c"])).to(device)
# adversary trains on full feature
for p in adv.parameters(): p.requires_grad = True

# --- Loss & optimizer ---
# cross-entropy with label smoothing
ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
def entropy_loss(logits):
    probs = torch.exp(logits)
    return -torch.mean(torch.sum(probs * logits, dim=1))

# collect parameters: layer4 + head + adv
trainable = []
for p in backbone.parameters():
    if p.requires_grad: trainable.append(p)
trainable += list(head.parameters()) + list(adv.parameters())
optimizer = torch.optim.Adam(trainable, lr=config["lr"])

# early stopping setup
best_cls = float('inf')
epochs_no_improve = 0

# --- Training Loop ---
for epoch in range(config["num_epochs"]):
    backbone.train(); head.train(); adv.train()
    # scheduler for adversary weight
    if epoch < config["warmup_epochs"]:
        lambda_adv = 0.0
    else:
        lambda_adv = config["lambda_max"] * math.log(epoch - config["warmup_epochs"] + 2) / \
                     math.log(config["num_epochs"] - config["warmup_epochs"] + 2)
        lambda_adv = min(lambda_adv, config["lambda_max"])

    total_cls_loss = 0.0
    total_adv_loss = 0.0
    loop = tqdm(train_loader, desc=f"[Epoch {epoch+1}] λ={lambda_adv:.4f}")
    for images, race_labels in loop:
        images = images.to(device)
        race_labels = race_labels.to(device)
        # forward
        features = backbone(images)
        r_logits, g_logits, a_logits = head(features)
        adv_logits = adv(features, lambda_adv)
        # labels for gender & age
        idx = race_labels.cpu().numpy()
        g_labels = torch.tensor([label_maps['gender'][v] for v in train_set.df.loc[idx,'gender']], device=device)
        a_labels = torch.tensor([label_maps['age'][v] for v in train_set.df.loc[idx,'age']], device=device)
        # classification losses
        loss_r = ce_loss(r_logits, race_labels) * config['task_weights']['race']
        loss_g = ce_loss(g_logits, g_labels)    * config['task_weights']['gender']
        loss_a = ce_loss(a_logits, a_labels)    * config['task_weights']['age']
        cls_loss = loss_r + loss_g + loss_a
        adv_loss = entropy_loss(adv_logits)
        loss = cls_loss + lambda_adv * adv_loss
        # backward
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, config['grad_clip'])
        optimizer.step()
        total_cls_loss += cls_loss.item()
        total_adv_loss += adv_loss.item()
        loop.set_postfix({'L_cls':f"{total_cls_loss:.2f}",'L_adv':f"{total_adv_loss:.2f}"})
    # logging
    print(f"[Epoch {epoch+1}] CLs={total_cls_loss:.4f} | Adv={total_adv_loss:.4f}")
    # early stop on classification loss
    if total_cls_loss < best_cls - 1e-3:
        best_cls = total_cls_loss; epochs_no_improve = 0
        # save best
        torch.save(backbone.state_dict(),os.path.join(config['save_dir'],'debiased_backbone.pth'))
        torch.save(head.state_dict(),os.path.join(config['save_dir'],'debiased_head.pth'))
        torch.save(adv.state_dict(),os.path.join(config['save_dir'],'debiased_adversary.pth'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= config['early_stop_patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break
# final
with open(os.path.join(config['save_dir'],'config.json'),'w') as f:
    json.dump(config,f,indent=4)
print(f"Saved best debiased model to {config['save_dir']}")

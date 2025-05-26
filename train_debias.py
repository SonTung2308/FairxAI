import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from utils.dataloader import get_fairface_loader, get_cf_pair_loader, LABEL_MAPS
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ---- Gradient Reversal Layer ----
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None

class GRL(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_
    def set_lambda(self, lambda_):
        self.lambda_ = lambda_
    def forward(self, x):
        return GradientReversal.apply(x, self.lambda_)

# ---- Model ----
class FairXAIResNet(nn.Module):
    def __init__(self, num_classes=7, adv_dim=128, proj_dim=128, grl_lambda=1.0):
        super().__init__()
        backbone = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # [B,2048,1,1]
        self.feat_dim = 2048
        self.classifier = nn.Linear(self.feat_dim, num_classes)
        self.grl = GRL(grl_lambda)
        self.adv = nn.Sequential(
            nn.Linear(self.feat_dim, adv_dim), nn.ReLU(),
            nn.Dropout(0.2),  # thêm dropout cho adv head
            nn.Linear(adv_dim, adv_dim), nn.ReLU(),
            nn.Linear(adv_dim, 7)
        )
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim)
        )
    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        logits = self.classifier(feat)
        adv_logits = self.adv(self.grl(feat))
        proj = self.projector(feat)
        return logits, adv_logits, proj, feat

def fair_contrastive_loss(anchor, positive, negatives=None, temperature=0.07):
    anchor = F.normalize(anchor, dim=1)
    positive = F.normalize(positive, dim=1)
    pos_sim = torch.sum(anchor * positive, dim=1, keepdim=True) / temperature
    if negatives is not None:
        negatives = F.normalize(negatives, dim=2)
        neg_sim = torch.bmm(anchor.unsqueeze(1), negatives.transpose(1,2)).squeeze(1) / temperature
        logits = torch.cat([pos_sim, neg_sim], dim=1)
    else:
        logits = pos_sim
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=anchor.device)
    return F.cross_entropy(logits, labels)

def get_stage(epoch, total_epochs):
    if epoch < 0.2 * total_epochs:
        return 1
    elif epoch < 0.8 * total_epochs:
        return 2
    else:
        return 3

def train(model, loader_clf, loader_cf, optimizer, num_epochs=30, device="cuda"):
    model.train()
    for epoch in range(num_epochs):
        stage = get_stage(epoch, num_epochs)
        # GRL lambda và adv_weight tăng rất chậm, không vượt quá 0.1/0.5
        if stage == 1:
            grl_lambda = 0.0
        elif stage == 2:
            stage2_start = int(0.2 * num_epochs)
            stage2_end = int(0.8 * num_epochs)
            progress = (epoch - stage2_start) / (stage2_end - stage2_start)
            progress = max(0.0, min(1.0, progress))
            grl_lambda = min(0.5, 0.5 * progress)  # max 0.5
        else:
            grl_lambda = 0.5
        model.grl.set_lambda(grl_lambda)

        if stage == 1:
            adv_weight = 0.0
            contr_weight = 0.0
        elif stage == 2:
            progress = (epoch - int(0.2 * num_epochs)) / (int(0.8 * num_epochs) - int(0.2 * num_epochs))
            progress = max(0.0, min(1.0, progress))
            adv_weight = 0.1 * progress  # max 0.1 (rất thấp)
            contr_weight = 0.1 * progress
        else:
            adv_weight = 0.1
            contr_weight = 0.1

        # ---- Adversarial Debiasing ----
        epoch_loss_task = 0.0
        epoch_loss_adv = 0.0
        adv_correct = 0
        adv_total = 0
        num_batches_clf = 0
        for images, y_class, y_demo in tqdm(loader_clf, desc=f"Epoch {epoch+1} [clf]", ncols=120):
            images = images.to(device)
            y_class = y_class.to(device)
            y_demo = y_demo.to(device)
            optimizer.zero_grad()
            logits, adv_logits, proj, feat = model(images)
            loss_task = F.cross_entropy(logits, y_class)
            loss_adv = F.cross_entropy(adv_logits, y_demo)
            loss_adv_clamped = torch.clamp(loss_adv, max=10.0)
            _, pred_demo = adv_logits.max(1)
            adv_correct += (pred_demo == y_demo).sum().item()
            adv_total += y_demo.size(0)
            if stage == 1:
                loss = loss_task
            else:
                loss = loss_task - adv_weight * loss_adv_clamped  # maximize adv loss!
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss_task += loss_task.item()
            epoch_loss_adv += loss_adv.item()
            num_batches_clf += 1

        # ---- Fair Contrastive (CF Pairs) ----
        epoch_loss_contr = 0.0
        num_batches_cf = 0
        if loader_cf is not None and stage > 1:
            for orig_img, y_orig, demo_orig, cf_img, y_cf, demo_cf in tqdm(loader_cf, desc=f"Epoch {epoch+1} [cf]", ncols=120):
                orig_img = orig_img.to(device)
                cf_img = cf_img.to(device)
                optimizer.zero_grad()
                _, _, proj_orig, _ = model(orig_img)
                _, _, proj_cf, _ = model(cf_img)
                loss_contr = fair_contrastive_loss(proj_orig, proj_cf)
                loss = contr_weight * loss_contr
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_loss_contr += loss_contr.item()
                num_batches_cf += 1

        avg_loss_task = epoch_loss_task / num_batches_clf if num_batches_clf > 0 else 0.0
        avg_loss_adv = epoch_loss_adv / num_batches_clf if num_batches_clf > 0 else 0.0
        adv_acc = adv_correct / adv_total if adv_total > 0 else 0.0
        avg_loss_contr = epoch_loss_contr / num_batches_cf if num_batches_cf > 0 else 0.0
        print(f"[Epoch {epoch+1}] Stage={stage} loss_task={avg_loss_task:.4f} loss_adv={avg_loss_adv:.4f} adv_acc={adv_acc:.3f} loss_contr={avg_loss_contr:.4f}")
        print(f"           Weights: adv_weight={adv_weight:.4f} contr_weight={contr_weight:.4f} grl_lambda={grl_lambda:.4f}")

        # (Optional) Save checkpoint mỗi 10 epochs hoặc cuối train
        if (epoch+1) % 10 == 0:
            save_path = f"checkpoints/debiased/d_model_epoch{epoch+1}.pth"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"[LOG] Saved checkpoint to {save_path}")

    # Save final model
    save_path = "checkpoints/debiased/d_model.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[LOG] Final model saved to {save_path}")

# ---- MAIN ----
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FairXAIResNet(num_classes=7).to(device)
    # load_pretrained_weights(model, "checkpoints/model.pth")

    loader_clf = get_fairface_loader(
        csv_file="data/splits/train_augmented.csv",
        label_maps=LABEL_MAPS,
        label_type="race",
        img_root="data/images/train",
        batch_size=64,
        shuffle=True,
        num_workers=4,
        train=True
    )

    loader_cf = get_cf_pair_loader(
        csv_file="data/splits/train_augmented.csv",
        label_maps=LABEL_MAPS,
        label_type="race",
        img_root="data/images/train",
        batch_size=32,
        shuffle=True,
        num_workers=4,
        train=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    train(model, loader_clf, loader_cf, optimizer, num_epochs=30, device=device)

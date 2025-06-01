import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from utils.dataloader import get_fairface_loader, get_cf_pair_loader, LABEL_MAPS
from tqdm import tqdm
import numpy as np
import random
import json
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import confusion_matrix
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from utils.supcon_loss import supervised_contrastive_loss

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)

# Gradient Reversal Layer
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

class FairXAIResNet(nn.Module):
    def __init__(self, num_classes=7, adv_dim=128, proj_dim=128, grl_lambda=1.0):
        super().__init__()
        backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.feat_dim = 2048
        self.classifier = nn.Linear(self.feat_dim, num_classes)
        self.grl = GRL(grl_lambda)
        self.adv = nn.Sequential(
            nn.Linear(self.feat_dim, adv_dim), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(adv_dim, 7)
        )
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, proj_dim), 
            nn.ReLU(), 
            nn.Linear(proj_dim, proj_dim)
        )
    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        logits = self.classifier(feat)
        adv_logits = self.adv(self.grl(feat))
        proj = self.projector(feat)
        return logits, adv_logits, proj, feat

def improved_schedule(epoch, total_epochs, max_weight=0.3, warmup_epochs=5):
    if epoch < warmup_epochs:
        return max_weight * (epoch / warmup_epochs) * 0.1
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return max_weight * (0.5 * (1 + np.cos(np.pi * progress)))

def adaptive_weight_balance(task_loss, adv_loss, target_ratio=0.2):
    if adv_loss.item() < 1e-6:
        return 0.0
    ratio = task_loss.item() / adv_loss.item()
    return min(target_ratio * ratio, 1.0)

def multiclass_eod(y_true, y_pred, sensitive_features):
    eod_per_class = {}
    unique_classes = np.unique(y_true)
    for c in unique_classes:
        y_true_bin = (y_true == c).astype(int)
        y_pred_bin = (y_pred == c).astype(int)
        try:
            eod = equalized_odds_difference(y_true_bin, y_pred_bin, sensitive_features=sensitive_features)
            eod_per_class[str(c)] = float(eod)
        except Exception:
            eod_per_class[str(c)] = None
    valid_eods = [v for v in eod_per_class.values() if v is not None]
    summary = {
        'mean': float(np.mean(valid_eods)) if valid_eods else None,
        'max': float(np.max(valid_eods)) if valid_eods else None,
        'min': float(np.min(valid_eods)) if valid_eods else None,
    }
    return eod_per_class, summary

def train(model, loader_clf, loader_cf, loader_val, num_epochs=60, device="cuda", alpha_fair=0.15):
    optimizer_main = torch.optim.AdamW(
        list(model.backbone.parameters()) + list(model.classifier.parameters()) + list(model.projector.parameters()),
        lr=1e-4, weight_decay=1e-4
    )
    optimizer_adv = torch.optim.AdamW(
        model.adv.parameters(),
        lr=2e-4, weight_decay=1e-4
    )
    scheduler_main = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_main, T_max=num_epochs)
    scheduler_adv = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adv, T_max=num_epochs)

    best_score = -1e9
    best_epoch = -1
    best_model = None
    loss_log, acc_log, fair_log, adv_cm_log = [], [], [], []

    print("Starting improved debiasing training...")

    for epoch in range(num_epochs):
        model.train()
        grl_lambda = improved_schedule(epoch, num_epochs, max_weight=0.5, warmup_epochs=5)
        base_adv_weight = improved_schedule(epoch, num_epochs, max_weight=0.3, warmup_epochs=10)
        contr_weight = improved_schedule(epoch, num_epochs, max_weight=0.2, warmup_epochs=8)
        model.grl.set_lambda(grl_lambda)

        epoch_loss_task = 0.0
        epoch_loss_adv = 0.0
        epoch_loss_contr = 0.0
        adv_correct = 0
        adv_total = 0
        adv_true, adv_pred = [], []
        num_batches_clf = 0

        print(f"\n[Epoch {epoch+1}/{num_epochs}] Weights: grl_λ={grl_lambda:.3f}, adv_w={base_adv_weight:.3f}, contr_w={contr_weight:.3f}")

        # ---- Main classification training ----
        for images, y_class, group_attrs in tqdm(loader_clf, desc=f"Classification", ncols=100):
            images = images.to(device)
            y_class = y_class.to(device)
            y_demo = group_attrs[:, 0].to(device)  # race_7c

            logits, adv_logits, proj, feat = model(images)
            loss_task = F.cross_entropy(logits, y_class)
            loss_adv = F.cross_entropy(adv_logits, y_demo, label_smoothing=0.1)
            adv_weight = adaptive_weight_balance(loss_task, loss_adv, target_ratio=base_adv_weight)
            total_loss = loss_task + adv_weight * loss_adv

            optimizer_main.zero_grad()
            optimizer_adv.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer_main.step()
            optimizer_adv.step()

            epoch_loss_task += loss_task.item()
            epoch_loss_adv += loss_adv.item()
            _, pred_demo = adv_logits.max(1)
            adv_correct += (pred_demo == y_demo).sum().item()
            adv_total += y_demo.size(0)
            adv_true.extend(y_demo.cpu().tolist())
            adv_pred.extend(pred_demo.cpu().tolist())
            num_batches_clf += 1

        # ---- SupCon Contrastive learning on CF pairs ----
        num_batches_cf = 0
        if loader_cf is not None and contr_weight > 0:
            for orig_img, y_orig, demo_orig, cf_img, y_cf, demo_cf in tqdm(loader_cf, desc=f"Contrastive", ncols=100):
                orig_img = orig_img.to(device)
                cf_img = cf_img.to(device)
                orig_labels = y_orig.to(device)
                cf_labels = y_cf.to(device)
                all_imgs = torch.cat([orig_img, cf_img], dim=0)
                all_labels = torch.cat([orig_labels, cf_labels], dim=0)

                optimizer_main.zero_grad()

                _, _, proj, _ = model(all_imgs)
                # Fairness-aware: dùng label race_7c cho SupCon
                loss_contr = supervised_contrastive_loss(proj, labels=all_labels)
                total_loss = contr_weight * loss_contr

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer_main.step()

                epoch_loss_contr += loss_contr.item()
                num_batches_cf += 1

        scheduler_main.step()
        scheduler_adv.step()

        avg_loss_task = epoch_loss_task / num_batches_clf if num_batches_clf > 0 else 0.0
        avg_loss_adv = epoch_loss_adv / num_batches_clf if num_batches_clf > 0 else 0.0
        avg_loss_contr = epoch_loss_contr / num_batches_cf if num_batches_cf > 0 else 0.0
        adv_acc = adv_correct / adv_total if adv_total > 0 else 0.0

        cm = confusion_matrix(adv_true, adv_pred, labels=list(range(7)))
        adv_cm_log.append((epoch+1, cm.tolist()))
        print(f"Train - Task: {avg_loss_task:.4f}, Adv: {avg_loss_adv:.4f} (acc: {adv_acc:.3f}), Contr: {avg_loss_contr:.4f}")

        # ---- Validation & fairness ----
        if loader_val is not None:
            model.eval()
            all_preds, all_labels, all_groups = [], [], []
            val_loss = 0.0
            with torch.no_grad():
                for images, labels, group_attrs in tqdm(loader_val, desc="Validation", ncols=100):
                    images = images.to(device)
                    labels = labels.to(device)
                    logits, *_ = model(images)
                    val_loss += F.cross_entropy(logits, labels).item()
                    preds = logits.argmax(dim=1).cpu().numpy()
                    all_preds.append(preds)
                    all_labels.append(labels.cpu().numpy())
                    all_groups.append(group_attrs.numpy())
            y_true = np.concatenate(all_labels)
            y_pred = np.concatenate(all_preds)
            groups = np.concatenate(all_groups)
            acc = (y_true == y_pred).mean()
            val_loss = val_loss / len(loader_val)
            try:
                dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=groups[:,0])
                eod_per_class, eod_summary = multiclass_eod(y_true, y_pred, groups[:,0])
                eod_mean = eod_summary['mean'] if eod_summary['mean'] is not None else 0.0
            except Exception as e:
                print(f"Warning: Fairness metrics calculation failed: {e}")
                dpd = 0.0
                eod_mean = 0.0
            fair_gap = abs(dpd) + abs(eod_mean)
            fair_score = acc - alpha_fair * fair_gap
            print(f"Val   - Acc: {acc:.4f}, Loss: {val_loss:.4f}, DPD: {dpd:.4f}, EOD: {eod_mean:.4f}, Score: {fair_score:.4f}")
            loss_log.append([avg_loss_task, avg_loss_adv, avg_loss_contr])
            acc_log.append(acc)
            fair_log.append([dpd, eod_mean])
            if fair_score > best_score:
                best_score = fair_score
                best_epoch = epoch + 1
                best_model = model.state_dict().copy()
                save_path = "checkpoints/debiased/best_model.pth"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(best_model, save_path)
                print(f"★ NEW BEST MODEL saved (epoch {best_epoch}, score: {fair_score:.4f})")

    print(f"\nTraining completed! Best model from epoch {best_epoch} with score {best_score:.4f}")
    save_dir = "checkpoints/debiased"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pth"))
    np.save(os.path.join(save_dir, "loss_curve.npy"), np.array(loss_log))
    np.save(os.path.join(save_dir, "acc_curve.npy"), np.array(acc_log))
    np.save(os.path.join(save_dir, "fair_curve.npy"), np.array(fair_log))
    with open(os.path.join(save_dir, "adv_confusion_log.json"), "w") as f:
        json.dump(adv_cm_log, f, indent=2)
    if best_model is not None:
        torch.save(best_model, os.path.join(save_dir, "best_model.pth"))
    print(f"All results saved to {save_dir}/")
    return model, best_model

if __name__ == "__main__":
    print("=== Improved Fair XAI Training ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print(f"Using device: {device}")
    model = FairXAIResNet(num_classes=7).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Loading datasets...")
    loader_clf = get_fairface_loader(
        csv_file="data/splits/train_augmented.csv",
        label_maps=LABEL_MAPS,
        label_type="race_7c",
        img_root="data/images/train",
        batch_size=64,
        shuffle=True,
        num_workers=4,
        train=True
    )
    loader_val = get_fairface_loader(
        csv_file="data/splits/validation.csv",
        label_maps=LABEL_MAPS,
        label_type="race_7c",
        img_root="data/images/validation",
        batch_size=64,
        shuffle=False,
        num_workers=4,
        train=False
    )
    loader_cf = get_cf_pair_loader(
        csv_file="data/splits/train_augmented.csv",
        label_maps=LABEL_MAPS,
        label_type="race_7c",
        img_root="data/images/train",
        batch_size=32,
        shuffle=True,
        num_workers=4,
        train=True
    )
    print(f"Train batches: {len(loader_clf)}, Val batches: {len(loader_val)}, CF batches: {len(loader_cf)}")
    final_model, best_model = train(
        model=model,
        loader_clf=loader_clf,
        loader_cf=loader_cf,
        loader_val=loader_val,
        num_epochs=60,
        device=device,
        alpha_fair=0.15
    )
    print("Training completed successfully!")
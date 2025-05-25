import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter, defaultdict
import numpy as np
from tqdm import tqdm
import pandas as pd

# =========================
# 1. MODEL COMPONENTS
# =========================

class FairAttentionModule(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.attention_weights = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, feature_dim),
            nn.Sigmoid()
        )
    def forward(self, features):
        attention = self.attention_weights(features)
        return features * attention

class FairClassifierNetwork(nn.Module):
    """Classifier backbone + attention."""
    def __init__(self, input_dim, num_classes, hidden_dims=[512,256,128]):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]), nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]), nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.BatchNorm1d(hidden_dims[2]), nn.ReLU(),
        )
        self.attention = FairAttentionModule(hidden_dims[-1])
        self.classifier_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1]//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dims[-1]//2, num_classes)
        )
    def forward(self, x, return_features=False):
        features = self.feature_extractor(x)
        attended = self.attention(features)
        logits = self.classifier_head(attended)
        if return_features:
            return logits, attended
        return logits

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output): return -grad_output

class DemographicDiscriminator(nn.Module):
    """Adversarial branch to predict sensitive attribute (e.g., race)."""
    def __init__(self, feature_dim, num_demographics):
        super().__init__()
        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, feature_dim//2),
            nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(feature_dim//2, feature_dim//4),
            nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(feature_dim//4, num_demographics)
        )
    def forward(self, features):
        rev = GradientReversalLayer.apply(features)
        return self.discriminator(rev)

# (Bạn mở rộng thêm CounterfactualGenerator, FairnessConstraintModule, Disentangler nếu muốn, ở bản minimal sẽ ghép vào training block)

# =========================
# 2. DATASET + DATALOADER
# =========================

class FairDataset(torch.utils.data.Dataset):
    """
    - Đảm bảo __getitem__ trả về: (feature, label, demographic, (cf_feature, cf_label, cf_demo))
    - Nếu không có cf, trả về None ở slot cuối.
    """
    def __init__(self, csv_path, features_dir, cf_csv_path=None):
        # Load from CSVs
        self.samples = pd.read_csv(csv_path)
        if cf_csv_path:
            self.cf_samples = pd.read_csv(cf_csv_path)
        else:
            self.cf_samples = None
        self.features_dir = features_dir
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        # Xử lý load feature (ví dụ npy hoặc trực tiếp tensor)
        sample = self.samples.iloc[idx]
        x = torch.from_numpy(np.load(os.path.join(self.features_dir, sample['file']+'.npy'))).float()
        y = sample['label']
        demo = sample['demographic']   # (vd: race)
        # Counterfactual part nếu có:
        if self.cf_samples is not None:
            cf = self.cf_samples.iloc[idx]
            x_cf = torch.from_numpy(np.load(os.path.join(self.features_dir, cf['file']+'.npy'))).float()
            y_cf = cf['label']
            demo_cf = cf['demographic']
            return x, y, demo, x_cf, y_cf, demo_cf
        return x, y, demo, None, None, None

def get_balanced_sampler(dataset):
    # Stratified sampling để tránh class imbalance
    y = [dataset.samples.iloc[i]['label'] for i in range(len(dataset))]
    demo = [dataset.samples.iloc[i]['demographic'] for i in range(len(dataset))]
    label_demo = [(a,b) for a,b in zip(y, demo)]
    count = Counter(label_demo)
    weights = [1.0 / count[x] for x in label_demo]
    return WeightedRandomSampler(weights, len(weights), replacement=True)

def get_fair_loaders(train_csv, cf_csv, features_dir, batch_size=64):
    dataset = FairDataset(train_csv, features_dir, cf_csv)
    sampler = get_balanced_sampler(dataset)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    return loader

# =========================
# 3. LOSS BLOCKS
# =========================

def demographic_parity_loss(predictions, demographics):
    dp_losses = []
    unique_groups = torch.unique(demographics)
    rates = []
    for group in unique_groups:
        group_mask = (demographics == group)
        group_preds = predictions[group_mask]
        rate = torch.mean(group_preds[:, 1]) if group_preds.size(0) > 0 else torch.tensor(0.0, device=predictions.device)
        rates.append(rate)
    for i in range(len(rates)):
        for j in range(i+1, len(rates)):
            dp_losses.append(torch.abs(rates[i] - rates[j]))
    return torch.mean(torch.stack(dp_losses)) if dp_losses else torch.tensor(0.0, device=predictions.device)

def equalized_odds_loss(predictions, labels, demographics):
    eo_losses = []
    unique_groups = torch.unique(demographics)
    group_metrics = {}
    for group in unique_groups:
        group_mask = (demographics == group)
        group_preds = predictions[group_mask]
        group_labels = labels[group_mask]
        binary_preds = (group_preds[:, 1] > 0.5).float()
        tp = torch.sum((binary_preds == 1) & (group_labels == 1))
        fn = torch.sum((binary_preds == 0) & (group_labels == 1))
        tpr = tp / (tp + fn + 1e-8)
        fp = torch.sum((binary_preds == 1) & (group_labels == 0))
        tn = torch.sum((binary_preds == 0) & (group_labels == 0))
        fpr = fp / (fp + tn + 1e-8)
        group_metrics[group.item()] = {'tpr': tpr, 'fpr': fpr}
    groups = list(group_metrics.keys())
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            eo_losses.append(torch.abs(group_metrics[groups[i]]['tpr'] - group_metrics[groups[j]]['tpr']))
            eo_losses.append(torch.abs(group_metrics[groups[i]]['fpr'] - group_metrics[groups[j]]['fpr']))
    return torch.mean(torch.stack(eo_losses)) if eo_losses else torch.tensor(0.0, device=predictions.device)

def counterfactual_consistency_loss(original_logits, cf_logits):
    return F.mse_loss(F.softmax(original_logits, dim=1), F.softmax(cf_logits, dim=1))

# =========================
# 4. TRAINING ALGORITHM
# =========================

class DebiasedTrainer:
    def __init__(self, model_cfg, train_cfg):
        self.device = torch.device(train_cfg['device'])
        self.classifier = FairClassifierNetwork(**model_cfg['classifier']).to(self.device)
        self.adv = DemographicDiscriminator(model_cfg['classifier']['hidden_dims'][-1], model_cfg['num_demographics']).to(self.device)
        self.opt_cls = torch.optim.AdamW(self.classifier.parameters(), lr=train_cfg['classifier_lr'], weight_decay=1e-5)
        self.opt_adv = torch.optim.AdamW(self.adv.parameters(), lr=train_cfg['discriminator_lr'], weight_decay=1e-5)
        self.scheduler_cls = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.opt_cls, T_0=10, T_mult=2)
        self.scheduler_adv = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.opt_adv, T_0=10, T_mult=2)
        self.lambda_adv = train_cfg['lambda_adversarial']
        self.lambda_cf = train_cfg['lambda_counterfactual']
        self.lambda_fairness = train_cfg['lambda_fairness']
        self.warmup_epochs = train_cfg['warmup_epochs']
        self.total_epochs = train_cfg['total_epochs']
        self.max_grad_norm = train_cfg['max_grad_norm']

    def train(self, loader):
        for epoch in range(self.total_epochs):
            self.classifier.train(); self.adv.train()
            metrics = defaultdict(float)
            for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{self.total_epochs}"):
                (x, y, demo, x_cf, y_cf, demo_cf) = batch
                x, y, demo = x.to(self.device), y.to(self.device), demo.to(self.device)
                # -- Phase 1: Standard + adversarial
                logits, features = self.classifier(x, return_features=True)
                loss_task = F.cross_entropy(logits, y)
                pred_demo = self.adv(features.detach()) # Only update adv branch
                loss_adv = F.cross_entropy(pred_demo, demo)
                # -- Phase 2: Counterfactual consistency
                if x_cf is not None:
                    x_cf, y_cf, demo_cf = x_cf.to(self.device), y_cf.to(self.device), demo_cf.to(self.device)
                    logits_cf, _ = self.classifier(x_cf, return_features=True)
                    loss_cf = counterfactual_consistency_loss(logits, logits_cf)
                else:
                    loss_cf = torch.tensor(0.0, device=self.device)
                # -- Phase 3: Fairness constraint
                dp_loss = demographic_parity_loss(F.softmax(logits, dim=1), demo)
                eo_loss = equalized_odds_loss(F.softmax(logits, dim=1), y, demo)
                # -- Combine all losses (dynamic weight example)
                epoch_factor = min(epoch/self.warmup_epochs, 1.0)
                fairness_weight = 1.0 + epoch_factor * 0.5
                total_loss = (loss_task
                    + self.lambda_adv * loss_adv
                    + self.lambda_cf * loss_cf
                    + fairness_weight * (0.2*dp_loss + 0.3*eo_loss)
                )
                self.opt_cls.zero_grad(); self.opt_adv.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), self.max_grad_norm)
                self.opt_cls.step(); self.opt_adv.step()
                self.scheduler_cls.step(epoch + batch[0].shape[0] / len(loader))
                self.scheduler_adv.step(epoch + batch[0].shape[0] / len(loader))
                # -- Log losses
                metrics['task'] += loss_task.item(); metrics['adv'] += loss_adv.item()
                metrics['cf'] += loss_cf.item(); metrics['dp'] += dp_loss.item(); metrics['eo'] += eo_loss.item()
            print(f"[Epoch {epoch+1}] Loss: task={metrics['task']:.4f} adv={metrics['adv']:.4f} cf={metrics['cf']:.4f} dp={metrics['dp']:.4f} eo={metrics['eo']:.4f}")

# =========================
# 5. MAIN ENTRYPOINT
# =========================

def main():
    # Cấu hình model, training (tùy ý chỉnh)
    model_cfg = {
        "classifier": {"input_dim": 512, "num_classes": 7, "hidden_dims": [512,256,128]},
        "num_demographics": 7,
    }
    train_cfg = {
        "device": "cuda",
        "classifier_lr": 1e-4,
        "discriminator_lr": 1e-4,
        "lambda_adversarial": 0.1,
        "lambda_counterfactual": 0.5,
        "lambda_fairness": 0.3,
        "warmup_epochs": 10,
        "total_epochs": 50,
        "max_grad_norm": 1.0,
    }
    # Tùy chỉnh đường dẫn dữ liệu
    train_csv = "data/splits/data_augmented.csv"
    cf_csv = None # Nếu bạn đã merge cf vào train_csv thì để None
    features_dir = "features/"
    loader = get_fair_loaders(train_csv, cf_csv, features_dir, batch_size=64)
    trainer = DebiasedTrainer(model_cfg, train_cfg)
    trainer.train(loader)

if __name__ == "__main__":
    main()

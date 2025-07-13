import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

import numpy as np
import matplotlib.pyplot as plt

# Giả sử hai file train_baseline.py và train_debias.py nằm cùng thư mục
from train_baseline import BaselineResNet
from train_debias import FairXAIResNet

from utils.dataloader import get_fairface_loader, LABEL_MAPS

# ----------------------------
# 1. Cấu hình chung & Load validation data
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
val_csv        = "data/splits/validation.csv"
val_img_root   = "data/images/validation"
batch_size_val = 64

val_loader = get_fairface_loader(
    csv_file=val_csv,
    label_maps=LABEL_MAPS,
    label_type="race_7c",
    img_root=val_img_root,
    batch_size=batch_size_val,
    shuffle=False,
    num_workers=4,
    train=False
)

# ----------------------------
# 2. Load 2 mô hình đã train
# ----------------------------
baseline_weights_path = "checkpoints/baseline/baseline_final.pth"
debiased_weights_path = "checkpoints/debiased/final_model.pth"

baseline_model = BaselineResNet(
    model_name="resnet50",
    pretrained_backbone=False,
    num_classes=7
).to(device)
baseline_model.load_state_dict(torch.load(baseline_weights_path, map_location=device))
baseline_model.eval()

debiased_model = FairXAIResNet(
    num_classes=7,
    adv_dim=256,
    proj_dim=128
).to(device)
debiased_model.load_state_dict(torch.load(debiased_weights_path, map_location=device))
debiased_model.eval()

# ----------------------------
# 3. Inference trên tập validation
# ----------------------------
y_true           = []
y_pred_baseline  = []
y_pred_debiased  = []
sensitive_groups = []  # race_7c lấy từ group_attrs[:,0]

with torch.no_grad():
    for images, labels, group_attrs in val_loader:
        images = images.to(device)
        labels_np = labels.cpu().numpy()

        # Baseline
        logits_baseline = baseline_model(images)
        preds_baseline  = logits_baseline.argmax(dim=1).cpu().numpy()

        # Debiased (FairXAIResNet) – forward trả về 4 giá trị, lấy logits đầu tiên
        logits_debiased, _, _, _ = debiased_model(images)
        preds_debiased = logits_debiased.argmax(dim=1).cpu().numpy()

        y_true.extend(labels_np.tolist())
        y_pred_baseline.extend(preds_baseline.tolist())
        y_pred_debiased.extend(preds_debiased.tolist())
        sensitive_groups.extend(group_attrs[:, 0].cpu().numpy().tolist())

y_true           = np.array(y_true)
y_pred_baseline  = np.array(y_pred_baseline)
y_pred_debiased  = np.array(y_pred_debiased)
sensitive_groups = np.array(sensitive_groups)

# ----------------------------
# 4. Tính toán metrics
# ----------------------------
metrics = {}

# --- Baseline metrics ---
baseline_acc     = accuracy_score(y_true, y_pred_baseline)
baseline_bal_acc = balanced_accuracy_score(y_true, y_pred_baseline)
baseline_dpd     = demographic_parity_difference(
    y_true, y_pred_baseline, sensitive_features=sensitive_groups
)
eod_list = []
for c in np.unique(y_true):
    y_true_bin = (y_true == c).astype(int)
    y_pred_bin = (y_pred_baseline == c).astype(int)
    try:
        eod_c = equalized_odds_difference(
            y_true_bin, y_pred_bin, sensitive_features=sensitive_groups
        )
        eod_list.append(abs(eod_c))
    except:
        eod_list.append(0.0)
baseline_eod = np.mean(eod_list)

metrics['Baseline'] = {
    'Accuracy': baseline_acc,
    'Balanced Accuracy': baseline_bal_acc,
    'Demographic Parity Difference': baseline_dpd,
    'Equalized Odds (Mean Abs)': baseline_eod
}

# --- Debiased metrics ---
debiased_acc     = accuracy_score(y_true, y_pred_debiased)
debiased_bal_acc = balanced_accuracy_score(y_true, y_pred_debiased)
debiased_dpd     = demographic_parity_difference(
    y_true, y_pred_debiased, sensitive_features=sensitive_groups
)
eod_list = []
for c in np.unique(y_true):
    y_true_bin = (y_true == c).astype(int)
    y_pred_bin = (y_pred_debiased == c).astype(int)
    try:
        eod_c = equalized_odds_difference(
            y_true_bin, y_pred_bin, sensitive_features=sensitive_groups
        )
        eod_list.append(abs(eod_c))
    except:
        eod_list.append(0.0)
debiased_eod = np.mean(eod_list)

metrics['Debiased'] = {
    'Accuracy': debiased_acc,
    'Balanced Accuracy': debiased_bal_acc,
    'Demographic Parity Difference': debiased_dpd,
    'Equalized Odds (Mean Abs)': debiased_eod
}

# In ra kết quả ra console
for model_name, vals in metrics.items():
    print(f"\n{model_name} Metrics:")
    for metric_name, value in vals.items():
        print(f"  {metric_name}: {value:.4f}")

# ----------------------------
# 5. Vẽ bar chart & lưu vào folder results
# ----------------------------
# Tạo thư mục 'results' nếu chưa tồn tại
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

labels           = list(metrics['Baseline'].keys())
baseline_vals    = [metrics['Baseline'][k] for k in labels]
debiased_vals    = [metrics['Debiased'][k] for k in labels]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='skyblue')
rects2 = ax.bar(x + width/2, debiased_vals, width, label='Debiased', color='salmon')

ax.set_ylabel('Giá trị Metric')
ax.set_title('Comparison: Baseline vs Debiased (Fairness & Accuracy)')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.legend()

# Hiển thị giá trị lên đầu mỗi cột
for rect in rects1 + rects2:
    height = rect.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(rect.get_x() + rect.get_width()/2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()

# Lưu biểu đồ ra file PNG trong thư mục 'results'
save_path = os.path.join(output_dir, "fairness_comparison.png")
plt.savefig(save_path, dpi=300)
plt.close(fig)  # Đóng figure để tiết kiệm bộ nhớ

print(f"\nĐã lưu biểu đồ vào: {save_path}")

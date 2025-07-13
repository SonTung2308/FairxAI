import os
import numpy as np
import matplotlib.pyplot as plt
import json

# ==== Config ====
RESULTS_DIR = "results/train_debias"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==== Load logs ====
loss_curve = np.load("checkpoints/debiased/loss_curve.npy")   # shape: [num_epochs, 3]
acc_curve = np.load("checkpoints/debiased/acc_curve.npy")     # shape: [num_epochs]
fair_curve = np.load("checkpoints/debiased/fair_curve.npy")   # shape: [num_epochs, 2]
with open("checkpoints/debiased/adv_confusion_log.json", "r") as f:
    adv_cm_log = json.load(f)  # list of (epoch, confusion matrix)

num_epochs = len(loss_curve)
epochs = np.arange(1, num_epochs + 1)

# ==== Compute fairness score ====
alpha_fair = 0.15  # Ensure this matches your training
fair_gap = np.abs(fair_curve[:,0]) + np.abs(fair_curve[:,1])
fair_score = acc_curve - alpha_fair * fair_gap

# ==== Plot function ====
def save_plot(x, y, ylabel, title, filename, smooth=True):
    plt.figure(figsize=(4,3))
    plt.plot(x, y, 'o-', label="results", markersize=3)
    if smooth:
        from scipy.ndimage import gaussian_filter1d
        y_smooth = gaussian_filter1d(y, sigma=2)
        plt.plot(x, y_smooth, 'orange', linestyle='--', label="smooth")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.close()

# ==== 1. Plot loss curves ====
save_plot(epochs, loss_curve[:,0], "Loss", "Classification Loss", "train_cls_loss.png")
save_plot(epochs, loss_curve[:,1], "Loss", "Adversarial Loss", "train_adv_loss.png")
save_plot(epochs, loss_curve[:,2], "Loss", "Contrastive Loss", "train_contr_loss.png")

# ==== 2. Accuracy & fairness ====
save_plot(epochs, acc_curve, "Accuracy", "Validation Accuracy", "val_accuracy.png")
save_plot(epochs, fair_curve[:,0], "DPD", "Demographic Parity Diff (DPD)", "val_dpd.png")
save_plot(epochs, fair_curve[:,1], "EOD", "Equalized Odds Diff (EOD)", "val_eod.png")
save_plot(epochs, fair_score, "Score", "Fairness-aware Score", "val_fair_score.png")

# ==== 3. Confusion matrix của adversarial head epoch tốt nhất ====
# Tìm epoch với fair_score cao nhất
best_idx = np.argmax(fair_score)
best_epoch, best_cm = adv_cm_log[best_idx]
best_cm = np.array(best_cm)

import seaborn as sns
plt.figure(figsize=(5,4))
sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title(f"Adversarial Confusion Matrix (epoch {best_epoch})")
plt.xlabel("Predicted group")
plt.ylabel("True group")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "adv_confusion_matrix_best.png"))
plt.close()

print(f"All plots saved to {RESULTS_DIR}/")
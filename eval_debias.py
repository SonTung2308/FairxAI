import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference
)

from utils.dataloader import get_fairface_loader, LABEL_MAPS
from train_debias import FairXAIResNet  # Thay 'your_train_file' bằng tên file chứa class FairXAIResNet

# ================================
# Multi‐class Equalized Odds Difference
# ================================
def multiclass_eod(y_true, y_pred, sensitive_features):
    eod_per_class = {}
    unique_classes = np.unique(y_true)
    for c in unique_classes:
        y_true_bin = (y_true == c).astype(int)
        y_pred_bin = (y_pred == c).astype(int)
        try:
            eod = equalized_odds_difference(
                y_true_bin,
                y_pred_bin,
                sensitive_features=sensitive_features
            )
            eod_per_class[str(c)] = float(eod)
        except Exception:
            eod_per_class[str(c)] = None

    valid_eods = [v for v in eod_per_class.values() if v is not None]
    summary = {
        "mean": float(np.mean(valid_eods)) if valid_eods else None,
        "max": float(np.max(valid_eods)) if valid_eods else None,
        "min": float(np.min(valid_eods)) if valid_eods else None,
    }
    return eod_per_class, summary

# ================================
# Đánh giá mô hình trên tập dữ liệu
# ================================
def evaluate_model(model, dataloader, device):
    """
    Chạy inference trên dataloader, trả về dictionary các metric:
      - accuracy
      - balanced_accuracy
      - demographic_parity_difference
      - equalized_odds_mean (mean across classes)
      - confusion_matrix
      - classification_report (theo lớp)
      - feature_fairness (chi tiêu đơn giản bằng std mean feature trên groups)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_groups = []
    all_feats = []

    with torch.no_grad():
        for images, labels, group_attrs in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            # forward pass
            logits, adv_logits, proj, feat = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()

            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
            all_groups.append(group_attrs[:, 0].numpy())  # group_attrs[:,0] = race_7c
            all_feats.append(feat.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    groups = np.concatenate(all_groups)
    features = np.concatenate(all_feats)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # Loss trung bình (nếu cần)
    # Chỉ tính loss nếu muốn in ra, không bắt buộc
    # avg_loss = np.mean([F.cross_entropy(torch.tensor(logit), torch.tensor(label), reduction='none').item()
    #                     for logit, label in zip(all_logits, all_labels)])

    # Fairness: Demographic Parity Difference
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=groups)

    # Equalized Odds Difference (one-vs-all)
    eod_per_class, eod_summary = multiclass_eod(y_true, y_pred, groups)
    eod_mean = eod_summary["mean"] if eod_summary["mean"] is not None else 0.0

    # Feature Fairness: tính std của mean feature trên từng group
    group_means = []
    unique_groups = np.unique(groups)
    for g in unique_groups:
        mask = (groups == g)
        if mask.sum() > 0:
            group_means.append(features[mask].mean(axis=0))
    if len(group_means) > 1:
        feature_fairness = float(np.std([gm.mean() for gm in group_means]))
    else:
        feature_fairness = 0.0

    # Confusion Matrix và Classification Report
    cm = confusion_matrix(y_true, y_pred)
    # Tên lớp theo race_7c
    race_labels = [
        "White",
        "Black",
        "Indian",
        "East Asian",
        "Southeast Asian",
        "Middle Eastern",
        "Latino"
    ]
    clf_report = classification_report(
        y_true,
        y_pred,
        target_names=race_labels,
        output_dict=True
    )

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "dpd": float(dpd),
        "eod_per_class": eod_per_class,
        "eod_summary": eod_summary,
        "eod_mean": float(eod_mean),
        "feature_fairness": feature_fairness,
        "confusion_matrix": cm.tolist(),
        "classification_report": clf_report
    }

# ================================
# Hàm vẽ Confusion Matrix heatmap
# ================================
def plot_confusion_matrix(cm, labels, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues"
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ================================
# Main: parse args, load model, chạy eval
# ================================
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation script for FairXAIResNet debiased model")
    
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to debiased model checkpoint (final_model.pth hoặc best_model.pth)")
    parser.add_argument("--eval_csv", type=str, default="data/splits/validation.csv", help="CSV file chứa danh sách ảnh validation và nhãn")
    parser.add_argument("--img_root", type=str, default="data/images/validation", help="Thư mục gốc chứa ảnh validation")
    parser.add_argument("--label_type", type=str, default="race_7c", choices=["race_7c", "gender", "age_group"], help="Loại nhãn để đánh giá (nhánh debias là 'race_7c'; các nhánh khác sử dụng mô hình gốc nếu cần)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size cho evaluation")
    parser.add_argument("--num_workers", type=int, default=4, help="Số workers cho DataLoader")
    parser.add_argument("--device", type=str, default="auto", help="Device để chạy (cuda, cpu hoặc auto)")
    parser.add_argument("--save_dir", type=str, default="eval_results", help="Thư mục để lưu kết quả đánh giá")
    
    return parser.parse_args()

def main():
    args = parse_args()

    # Thiết lập device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")

    # Tạo thư mục lưu kết quả
    os.makedirs(args.save_dir, exist_ok=True)

    # Load mô hình FairXAIResNet
    model = FairXAIResNet(
        num_classes=7, 
        adv_dim=256, 
        proj_dim=128, 
        grl_lambda=1.0
    ).to(device)

    print(f"Loading checkpoint from {args.checkpoint} ...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # Khi lưu training, file final_model.pth chỉ chứa state_dict của model
    model.load_state_dict(checkpoint)
    model.eval()

    # Tạo DataLoader cho tập validation
    val_loader = get_fairface_loader(
        csv_file=args.eval_csv,
        label_maps=LABEL_MAPS,
        label_type=args.label_type,
        img_root=args.img_root,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        train=False
    )
    print(f"Validation batches: {len(val_loader)}")

    # Chạy đánh giá
    print("\n=== Running evaluation ===")
    metrics = evaluate_model(model, val_loader, device)

    # Lưu metrics vào JSON
    metrics_path = os.path.join(args.save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[LOG] Metrics saved to {metrics_path}")

    # Vẽ confusion matrix
    cm = np.array(metrics["confusion_matrix"])
    labels = [
        "White",
        "Black",
        "Indian",
        "East Asian",
        "Southeast Asian",
        "Middle Eastern",
        "Latino"
    ]
    cm_path = os.path.join(args.save_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, labels, cm_path)
    print(f"[LOG] Confusion matrix saved to {cm_path}")

    # In tóm tắt một số chỉ số lên console
    print("\n=== Summary ===")
    print(f"Accuracy           : {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy  : {metrics['balanced_accuracy']:.4f}")
    print(f"DPD (DemParityDiff): {metrics['dpd']:.4f}")
    print(f"EOD mean           : {metrics['eod_mean']:.4f}")
    print(f"Feature Fairness   : {metrics['feature_fairness']:.6f}")
    print("\nClassification report:")
    # In classification report chi tiết
    for cls, vals in metrics["classification_report"].items():
        if cls not in ["accuracy", "macro avg", "weighted avg"]:
            precision = vals["precision"]
            recall = vals["recall"]
            f1score = vals["f1-score"]
            support = int(vals["support"])
            print(f"  {cls:15s} | P: {precision:.2f}  R: {recall:.2f}  F1: {f1score:.2f}  Sup: {support}")

    print("\nEvaluation completed.")

if __name__ == "__main__":
    main()

import os
import json
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

# ---- Import DataLoader và mapping chuẩn ----
from utils.dataloader import get_fairface_loader, LABEL_MAPS

# ==== Config ====
EVAL_CSV = 'data/splits/validation_with_group.csv'
IMG_DIR = 'data/images/validation'
LABEL_TYPES = ['race_7c', 'gender', 'age_group']
CKPT_ORIGINAL = 'checkpoints/model.pth'
CKPT_DEBIASED = 'checkpoints/debiased/best_model.pth'
RESULTS_DIR = 'results'
ORIG_DIR = f'{RESULTS_DIR}/original'
DEB_DIR = f'{RESULTS_DIR}/debiased'
os.makedirs(ORIG_DIR, exist_ok=True)
os.makedirs(DEB_DIR, exist_ok=True)
SENSITIVE_ATTRS = ['race_7c', 'gender', 'age_group']

index2group = {0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29", 4: "30-39", 5: "40-49", 6: "50-59", 7: "60-69", 8: "70+"}

# ==== Model loading ====
def load_original_model(device='cuda'):
    from models.resnet_backbone import ResNetBackbone
    from models.classifier_head import MultiHeadClassifier
    backbone = ResNetBackbone(model_name="resnet50", pretrained=False)
    head = MultiHeadClassifier(input_dim=backbone.output_dim, num_race_classes=7, num_gender_classes=2, num_age_classes=9)
    ckpt = torch.load(CKPT_ORIGINAL, map_location=device)
    backbone.load_state_dict(ckpt['backbone'])
    head.load_state_dict(ckpt['head'])
    backbone.to(device)
    head.to(device)
    backbone.eval()
    head.eval()
    return backbone, head

def load_debiased_model(device='cuda'):
    from train_debias import FairXAIResNet
    model = FairXAIResNet(num_classes=7)
    model.load_state_dict(torch.load(CKPT_DEBIASED, map_location=device))
    model.to(device)
    model.eval()
    return model

# ==== Inference chuẩn cho multi-head ====
def inference_multitask(backbone, head, dataloader, device='cuda'):
    """
    Trả về y_pred, y_true, attrs cho từng task: race_7c, gender, age_group
    """
    all_preds = {'race_7c': [], 'gender': [], 'age_group': []}
    all_labels = {'race_7c': [], 'gender': [], 'age_group': []}
    all_attrs = []
    for images, labels, demo_labels in dataloader:
        images = images.to(device)
        with torch.no_grad():
            feats = backbone(images)
            logits = head(feats)  # (race, gender, age)
            if isinstance(logits, (tuple, list)) and len(logits) == 3:
                preds_race = logits[0].argmax(dim=1).cpu().numpy()
                preds_gender = logits[1].argmax(dim=1).cpu().numpy()
                preds_age = logits[2].argmax(dim=1).cpu().numpy()
            else:
                raise RuntimeError("Expected multi-head output")
        all_preds['race_7c'].append(preds_race)
        all_preds['gender'].append(preds_gender)
        all_preds['age_group'].append(preds_age)
        # demo_labels: shape [B, 3], đúng thứ tự (race_7c, gender, age_group)
        all_labels['race_7c'].append(demo_labels[:, 0].cpu().numpy())
        all_labels['gender'].append(demo_labels[:, 1].cpu().numpy())
        all_labels['age_group'].append(demo_labels[:, 2].cpu().numpy())
        all_attrs.append(demo_labels.cpu().numpy())
    # Nối lại
    for key in all_preds.keys():
        all_preds[key] = np.concatenate(all_preds[key])
        all_labels[key] = np.concatenate(all_labels[key])
    all_attrs = np.concatenate(all_attrs)
    return all_preds, all_labels, all_attrs

# ==== Inference single-head debiased ====
def inference_debiased(model, dataloader, device='cuda'):
    all_preds, all_labels, all_attrs = [], [], []
    for images, labels, demo_labels in dataloader:
        images = images.to(device)
        with torch.no_grad():
            logits = model(images)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]  # Lấy race_7c
            preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())
        all_attrs.append(demo_labels.cpu().numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels), np.concatenate(all_attrs)

# ==== Fairness Evaluation: Multi-class EOD one-vs-all ====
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

def compute_fairness(y_true, y_pred, attrs, save_path, sensitive_attrs):
    results = {}
    for idx, attr in enumerate(sensitive_attrs):
        group = attrs[:, idx] if attrs.ndim > 1 else attrs
        n_class = len(np.unique(group))
        print(f"[LOG] {attr}: detected {n_class} classes: {np.unique(group)}")
        dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
        eod_per_class, eod_summary = multiclass_eod(y_true, y_pred, group)
        results[attr] = {
            'demographic_parity_difference': float(dpd),
            'equalized_odds_difference_per_class': eod_per_class,
            'equalized_odds_summary': eod_summary
        }
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[LOG] Fairness metrics saved to {save_path}")
    return results

# ==== Group Accuracy ====
def group_accuracy(y_true, y_pred, attrs, save_dir, sensitive_attrs):
    from fairlearn.metrics import MetricFrame
    for idx, attr in enumerate(sensitive_attrs):
        group = attrs[:, idx] if attrs.ndim > 1 else attrs
        frame = MetricFrame(metrics=accuracy_score, y_true=y_true, y_pred=y_pred, sensitive_features=group)
        per_group = frame.by_group
        fname = os.path.join(save_dir, f'group_acc_{attr}.json')
        with open(fname, 'w') as f:
            json.dump(per_group.to_dict(), f, indent=2)
        print(f"[LOG] Group accuracy by {attr} saved to {fname}")

# ==== Task Performance ====
def task_performance(y_true, y_pred, save_path):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    report = classification_report(y_true, y_pred, output_dict=True)
    with open(save_path, 'w') as f:
        json.dump({'accuracy': acc, 'f1_score': f1, 'report': report}, f, indent=2)
    print(f"[LOG] Task performance saved to {save_path}")
    return acc, f1

# ==== Plot Comparison ====
def compare_and_plot(metrics_orig, metrics_deb, plot_path):
    acc = [metrics_orig['accuracy'], metrics_deb['accuracy']]
    f1 = [metrics_orig['f1_score'], metrics_deb['f1_score']]
    x = np.arange(2)
    labels = ['Original', 'Debiased']
    plt.figure(figsize=(7, 5))
    plt.bar(x-0.15, acc, width=0.3, label='Accuracy')
    plt.bar(x+0.15, f1, width=0.3, label='F1-score')
    plt.xticks(x, labels)
    plt.ylabel('Score')
    plt.title('Task Performance Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"[LOG] Plot saved to {plot_path}")

# ==== MAIN ====
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Đánh giá cho từng nhánh
    for label_type in LABEL_TYPES:
        print(f"\n=== [EVAL] Branch: {label_type} ===")
        dl = get_fairface_loader(
            csv_file=EVAL_CSV,
            label_maps=LABEL_MAPS,
            label_type=label_type,
            img_root=IMG_DIR,
            batch_size=64,
            shuffle=False,
            num_workers=4,
            train=False
        )
        # === ORIGINAL ===
        backbone, head = load_original_model(device)
        all_preds, all_labels, attrs = inference_multitask(backbone, head, dl, device)
        y_pred_branch = all_preds[label_type]
        y_true_branch = all_labels[label_type]
        # Save prediction/results
        np.save(f'{ORIG_DIR}/pred.npy', y_pred_branch)
        np.save(f'{RESULTS_DIR}/y_true.npy', y_true_branch)
        np.save(f'{RESULTS_DIR}/attrs.npy', attrs)
        fairness_orig = compute_fairness(y_true_branch, y_pred_branch, attrs, f'{ORIG_DIR}/fairness.json', SENSITIVE_ATTRS)
        group_accuracy(y_true_branch, y_pred_branch, attrs, ORIG_DIR, SENSITIVE_ATTRS)
        acc_orig, f1_orig = task_performance(y_true_branch, y_pred_branch, f'{ORIG_DIR}/task_perf.json')
        metrics_orig = {'accuracy': acc_orig, 'f1_score': f1_orig}
        # === DEBIASED ===
        # Nếu debiased chỉ train race_7c, chỉ chạy inference_debiased với race_7c (nhánh khác giữ nguyên output original)
        if label_type == 'race_7c':
            model_deb = load_debiased_model(device)
            y_pred_deb, y_true_deb, attrs_deb = inference_debiased(model_deb, dl, device)
        else:
            # Nhánh phụ: lấy lại output original để đảm bảo file không lỗi (hoặc skip)
            y_pred_deb, y_true_deb, attrs_deb = y_pred_branch, y_true_branch, attrs
        np.save(f'{DEB_DIR}/pred.npy', y_pred_deb)
        fairness_deb = compute_fairness(y_true_deb, y_pred_deb, attrs_deb, f'{DEB_DIR}/fairness.json', SENSITIVE_ATTRS)
        group_accuracy(y_true_deb, y_pred_deb, attrs_deb, DEB_DIR, SENSITIVE_ATTRS)
        acc_deb, f1_deb = task_performance(y_true_deb, y_pred_deb, f'{DEB_DIR}/task_perf.json')
        metrics_deb = {'accuracy': acc_deb, 'f1_score': f1_deb}
        compare_and_plot(metrics_orig, metrics_deb, f'{RESULTS_DIR}/comparison.png')
    print("[LOG] Evaluation pipeline completed. Results are saved to results/original and results/debiased.")

if __name__ == "__main__":
    main()
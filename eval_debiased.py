import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
from utils.dataloader import FairFaceDataset, get_transforms
from torch.utils.data import DataLoader
from models.resnet_backbone import ResNetBackbone
from models.classifier_head import MultiHeadClassifier

def plot_confusion_matrix(y_true, y_pred, classes, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\u2705 Saved confusion matrix to {save_path}")

def plot_accuracy_line(results_df, save_path):
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=results_df, x="task", y="accuracy", marker="o")
    plt.title("Accuracy per Task")
    plt.ylabel("Accuracy")
    plt.xlabel("Task")
    plt.ylim(0, 1)
    plt.grid(True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\u2705 Saved accuracy line plot to {save_path}")

def plot_tradeoff(results_df, save_path):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=results_df, x="accuracy", y="macro avg f1", hue="task", s=100)
    plt.title("Trade-off: Accuracy vs Macro F1")
    plt.xlabel("Accuracy")
    plt.ylabel("Macro F1-score")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\u2705 Saved accuracy vs F1 trade-off plot to {save_path}")

def evaluate_per_class(val_csv, model_name="resnet50", label_type="race_7c", results=[]):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint of debiased model
    checkpoint = {
        "backbone": torch.load("checkpoints/debiased/debiased_backbone.pth", map_location=device),
        "head": torch.load("checkpoints/debiased/debiased_head.pth", map_location=device),
        "label_maps": pd.read_csv("data/splits/train.csv").pipe(lambda df: {
            "race_7c": {v: i for i, v in enumerate(sorted(df["race_7c"].dropna().unique()))},
            "gender": {v: i for i, v in enumerate(sorted(df["gender"].dropna().unique()))},
            "age": {v: i for i, v in enumerate(sorted(df["age"].dropna().unique()))},
        })
    }
    label_maps = checkpoint["label_maps"]
    race_classes = len(label_maps["race_7c"])
    gender_classes = len(label_maps["gender"])
    age_classes = len(label_maps["age"])

    # Dataset & loader
    dataset = FairFaceDataset(val_csv,
                              transform=get_transforms(train=False),
                              label_maps=label_maps,
                              label_type=label_type)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    # Build model
    backbone = ResNetBackbone(model_name=model_name, pretrained=False).to(device)
    head = MultiHeadClassifier(
        input_dim=backbone.output_dim,
        num_race_classes=race_classes,
        num_gender_classes=gender_classes,
        num_age_classes=age_classes
    ).to(device)

    backbone.load_state_dict(checkpoint["backbone"])
    head.load_state_dict(checkpoint["head"])

    backbone.eval()
    head.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            features = backbone(images)
            race_logits, gender_logits, age_logits = head(features)

            if label_type.startswith("race"):
                preds = race_logits.argmax(dim=1)
            elif label_type == "gender":
                preds = gender_logits.argmax(dim=1)
            elif label_type == "age":
                preds = age_logits.argmax(dim=1)
            else:
                raise ValueError(f"Invalid label_type: {label_type}")

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Decode class names
    label_map = label_maps[label_type]
    inverse_map = {v: k for k, v in label_map.items()}
    readable_labels = [str(inverse_map[i]) for i in sorted(inverse_map)]

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    clf_report = classification_report(all_labels, all_preds, target_names=readable_labels, output_dict=True)
    print(f"\n\U0001F4CA Classification Report ({label_type}):\n")
    print(classification_report(all_labels, all_preds, target_names=readable_labels))
    print(f"\u2705 Overall Accuracy: {acc * 100:.2f}%")

    # Append result
    results.append({
        "task": label_type,
        "accuracy": acc,
        "macro avg f1": clf_report["macro avg"]["f1-score"],
        "macro avg precision": clf_report["macro avg"]["precision"],
        "macro avg recall": clf_report["macro avg"]["recall"]
    })

    # Confusion Matrix
    os.makedirs("results/plots/debiased", exist_ok=True)
    plot_confusion_matrix(all_labels, all_preds, classes=readable_labels,
                          title=f"Confusion Matrix: {label_type}",
                          save_path=f"results/plots/debiased/cm_{label_type}.png")

    return results

if __name__ == "__main__":
    all_results = []
    all_results = evaluate_per_class("data/splits/validation.csv", model_name="resnet50", label_type="race_7c", results=all_results)
    all_results = evaluate_per_class("data/splits/validation.csv", model_name="resnet50", label_type="gender", results=all_results)
    all_results = evaluate_per_class("data/splits/validation.csv", model_name="resnet50", label_type="age", results=all_results)

    # Save CSV
    df = pd.DataFrame(all_results)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/debiased_entropy.csv", index=False)
    print("\n\U0001F4BE Saved evaluation results to results/debiased_entropy.csv")

    # Save plots
    plot_accuracy_line(df, save_path="results/plots/debiased/accuracy_lineplot.png")
    plot_tradeoff(df, save_path="results/plots/debiased/tradeoff_accuracy_vs_f1.png")

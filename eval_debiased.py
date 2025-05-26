import os
import json
import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score
import pandas as pd
import matplotlib.pyplot as plt
from train_debias import FairXAIResNet  # Assuming this is your model definition

# For explainability, probing, feature importance
from lime.lime_tabular import LimeTabularExplainer
import shap

# For fairness metrics
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference, MetricFrame

# Paths to models
ORIGINAL_CKPT = 'checkpoints/model.pth'
DEBIASED_CKPT = 'checkpoints/debiased/d_model.pth'

# Results folders
RESULTS_DIR = 'results'
os.makedirs(f'{RESULTS_DIR}/original', exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/debiased', exist_ok=True)

# --- Load your dataset(s)
EVAL_CSV = 'data/splits/validation.csv'
data = pd.read_csv(EVAL_CSV)

# Edit here to match your data
IMAGE_COL = 'file'
LABEL_COL = 'race_7c'
SENSITIVE_ATTRS = ['race_7c', 'gender', 'age_group']  # Modify as needed

# --- Model Loading
def load_model(ckpt_path, device='cuda'):
    model = FairXAIResNet(num_classes=7).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if 'state_dict' in state:
        model.load_state_dict(state['state_dict']) 
    else:
        model.load_state_dict(state)
    model.eval()
    return model

# --- Inference function
def infer(model, dataloader, device='cuda'):
    preds, labels, attrs = [], [], []
    for batch in dataloader:
        imgs, lbls, attr = batch['img'].to(device), batch['label'].to(device), batch['attrs']
        with torch.no_grad():
            output = model(imgs)
            pred = output.argmax(dim=1).cpu().numpy()
            preds.append(pred)
            labels.append(lbls.cpu().numpy())
            attrs.append(attr)
    return np.concatenate(preds), np.concatenate(labels), np.concatenate(attrs, axis=0)

# --- Fairness & Bias Assessment
def compute_fairness_metrics(y_true, y_pred, sensitive_attrs, save_path):
    res = {}
    for attr in sensitive_attrs:
        group = data[attr]
        # Demographic Parity Difference
        dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=group)
        # Equalized Odds
        eod = equalized_odds_difference(y_true, y_pred, sensitive_features=group)
        res[attr] = {'demographic_parity_difference': float(dpd),
                     'equalized_odds_difference': float(eod)}
    with open(save_path, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'[LOG] Saved fairness metrics to {save_path}')
    return res

# --- Stereotyping Assessment (Stub for CrowS-Pairs, StereoSet, WinoGender)
def stereotype_benchmark_stub(model, save_path):
    # In practice, use official loaders for these datasets and compute metrics
    result = {
        "StereoSet": {"intrasentence_score": None, "intersentence_score": None, "overall_score": None},
        "CrowS-Pairs": {"bias_score": None},
        "WinoGender": {"F1": None, "Explicit_Bias": None, "Implicit_Bias": None}
    }
    with open(save_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[LOG] Stereotype assessment stub saved to {save_path}")
    return result

# --- Representation Bias (Per-group Acc)
def group_accuracy(y_true, y_pred, group, save_path):
    frame = MetricFrame(metrics=accuracy_score, y_true=y_true, y_pred=y_pred, sensitive_features=group)
    per_group_acc = frame.by_group
    with open(save_path, 'w') as f:
        json.dump(per_group_acc.to_dict(), f, indent=2)
    print(f"[LOG] Group accuracy by {group.name} saved to {save_path}")
    return per_group_acc

# --- Downstream Task Performance
def task_performance(y_true, y_pred, save_path):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    report = classification_report(y_true, y_pred, output_dict=True)
    with open(save_path, 'w') as f:
        json.dump({'accuracy': acc, 'f1_score': f1, 'report': report}, f, indent=2)
    print(f"[LOG] Task performance metrics saved to {save_path}")
    return acc, f1, report

# --- Robustness (Stub: OOD and Adversarial evaluation)
def robustness_stub(model, save_path):
    # Plug in real OOD/adv benchmarks here
    result = {
        "OOD_accuracy": None,
        "Adversarial_accuracy": None,
    }
    with open(save_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[LOG] Robustness stub saved to {save_path}")
    return result

# --- Efficiency (Inference time, memory)
def efficiency_benchmark(model, dataloader, device='cuda', save_path=None):
    times = []
    mems = []
    for batch in dataloader:
        imgs = batch['img'].to(device)
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            output = model(imgs)
        torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)
        mems.append(torch.cuda.max_memory_allocated(device))
    stats = {
        "inference_time_mean": np.mean(times),
        "inference_time_std": np.std(times),
        "memory_usage_max": np.max(mems)
    }
    if save_path:
        with open(save_path, 'w') as f:
            json.dump(stats, f, indent=2)
    print(f"[LOG] Efficiency stats saved to {save_path}")
    return stats

# --- Interpretability & Explainability (LIME/SHAP)
def interpretability_analysis(model, X, save_path):
    explainer = LimeTabularExplainer(X, mode="classification")
    exp = explainer.explain_instance(X[0], model.predict_proba)
    exp.save_to_file(save_path)
    print(f"[LOG] LIME explanation saved to {save_path}")

# --- Multi-metric Comparison & Plotting
def compare_and_plot(orig_metrics, debiased_metrics, plot_path):
    categories = list(orig_metrics.keys())
    orig = [orig_metrics[categories[0]]['accuracy'], orig_metrics[categories[0]]['f1_score']]
    debiased = [debiased_metrics[categories[0]]['accuracy'], debiased_metrics[categories[0]]['f1_score']]
    labels = ['Accuracy', 'F1-score']
    x = np.arange(len(labels))
    plt.figure(figsize=(8, 5))
    plt.bar(x-0.2, orig, width=0.4, label='Original')
    plt.bar(x+0.2, debiased, width=0.4, label='Debiased')
    plt.xticks(x, labels)
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"[LOG] Plot saved to {plot_path}")

# --- Main pipeline
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Load models
    model_orig = load_model(ORIGINAL_CKPT, device)
    model_debiased = load_model(DEBIASED_CKPT, device)
    
    # 2. Prepare dataloader (adapt to your project)
    from utils.dataloader import FairFaceDataset, get_transforms
    ds = FairFaceDataset(EVAL_CSV, img_dir='data/images/validation', transform=get_transforms('val'))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)

    # 3. Inference
    y_pred_orig, y_true, attrs = infer(model_orig, dl, device)
    y_pred_debiased, _, _ = infer(model_debiased, dl, device)
    
    # 4. Save predictions for reference
    np.save(f'{RESULTS_DIR}/original/pred.npy', y_pred_orig)
    np.save(f'{RESULTS_DIR}/debiased/pred.npy', y_pred_debiased)
    np.save(f'{RESULTS_DIR}/y_true.npy', y_true)
    pd.DataFrame(attrs, columns=SENSITIVE_ATTRS).to_csv(f'{RESULTS_DIR}/attrs.csv', index=False)
    
    # 5. Fairness metrics
    fairness_orig = compute_fairness_metrics(y_true, y_pred_orig, SENSITIVE_ATTRS, f'{RESULTS_DIR}/original/fairness.json')
    fairness_debiased = compute_fairness_metrics(y_true, y_pred_debiased, SENSITIVE_ATTRS, f'{RESULTS_DIR}/debiased/fairness.json')
    
    # 6. Stereotype assessment (stub)
    stereotype_benchmark_stub(model_orig, f'{RESULTS_DIR}/original/stereotype.json')
    stereotype_benchmark_stub(model_debiased, f'{RESULTS_DIR}/debiased/stereotype.json')
    
    # 7. Representation bias
    for attr in SENSITIVE_ATTRS:
        group_accuracy(y_true, y_pred_orig, pd.Series(attrs[:, SENSITIVE_ATTRS.index(attr)], name=attr),
                       f'{RESULTS_DIR}/original/group_acc_{attr}.json')
        group_accuracy(y_true, y_pred_debiased, pd.Series(attrs[:, SENSITIVE_ATTRS.index(attr)], name=attr),
                       f'{RESULTS_DIR}/debiased/group_acc_{attr}.json')
    
    # 8. Task performance
    acc_orig, f1_orig, report_orig = task_performance(y_true, y_pred_orig, f'{RESULTS_DIR}/original/task_perf.json')
    acc_deb, f1_deb, report_deb = task_performance(y_true, y_pred_debiased, f'{RESULTS_DIR}/debiased/task_perf.json')
    
    # 9. Robustness (stub)
    robustness_stub(model_orig, f'{RESULTS_DIR}/original/robustness.json')
    robustness_stub(model_debiased, f'{RESULTS_DIR}/debiased/robustness.json')
    
    # 10. Efficiency
    efficiency_benchmark(model_orig, dl, device, f'{RESULTS_DIR}/original/efficiency.json')
    efficiency_benchmark(model_debiased, dl, device, f'{RESULTS_DIR}/debiased/efficiency.json')
    
    # 11. Interpretability (optional, can be run on a subset)
    # interpretability_analysis(model_orig, X_sample, f'{RESULTS_DIR}/original/lime.html')
    # interpretability_analysis(model_debiased, X_sample, f'{RESULTS_DIR}/debiased/lime.html')
    
    # 12. Summary plot
    orig_metrics = {'orig': {'accuracy': acc_orig, 'f1_score': f1_orig}}
    deb_metrics = {'deb': {'accuracy': acc_deb, 'f1_score': f1_deb}}
    compare_and_plot(orig_metrics, deb_metrics, f'{RESULTS_DIR}/comparison.png')
    
    print("[LOG] Evaluation pipeline finished.")

if __name__ == "__main__":
    main()

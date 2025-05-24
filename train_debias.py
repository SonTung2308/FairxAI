import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, balanced_accuracy_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.combine import SMOTETomek
from fairlearn.metrics import (
    MetricFrame, demographic_parity_difference, equalized_odds_difference
)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import ExponentiatedGradient, DemographicParity, EqualizedOdds
from fairlearn.reductions import GridSearch
import mlflow
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==================== Cấu hình pipeline ====================
class Config:
    SEED = 42
    TEST_SIZE = 0.2
    N_SPLITS = 5
    SMOTE_RATIO = 0.5
    LAMBDA_FAIR = 2.0
    EPOCHS = 20
    BATCH_SIZE = 64
    LR = 1e-3
    MODELS = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }
    SENSITIVE_ATTRS = ['age', 'gender', 'race_7c']
    MAIN_SENSITIVE = 'race_7c'
    TARGET = 'target'  # cột label

# =========== Giai đoạn 1: Auditing & Pre-processing ===========

class DataAuditor:
    def __init__(self, df, config):
        self.df = df.copy()
        self.config = config

    def audit_bias(self):
        bias_reports = {}
        for attr in self.config.SENSITIVE_ATTRS:
            if attr not in self.df.columns:
                logging.warning(f"[audit_bias] Skipping {attr} (not in dataframe columns)")
                continue
            logging.info(f"Phân tích bias trên thuộc tính: {attr}")
            mf = MetricFrame(
                metrics={'accuracy': accuracy_score},
                y_true=self.df[self.config.TARGET],
                y_pred=self.df[self.config.TARGET],
                sensitive_features=self.df[attr]
            )
            # Only compute demographic_parity_difference and equalized_odds_difference for binary classification
            y_unique = set(self.df[self.config.TARGET].unique())
            if y_unique == {0, 1} or y_unique == {-1, 1}:
                dp_diff = demographic_parity_difference(
                    self.df[self.config.TARGET], self.df[self.config.TARGET], sensitive_features=self.df[attr]
                )
                eo_diff = equalized_odds_difference(
                    self.df[self.config.TARGET], self.df[self.config.TARGET], sensitive_features=self.df[attr]
                )
            else:
                dp_diff = None
                eo_diff = None
                logging.warning(f"[audit_bias] Skipping demographic_parity_difference and equalized_odds_difference for non-binary target on {attr}")
            bias_reports[attr] = {
                'accuracy_by_group': mf.by_group,
                'demographic_parity_diff': dp_diff,
                'equalized_odds_diff': eo_diff
            }
        return bias_reports

    def correlation_analysis(self):
        # Only use numeric columns for correlation
        numeric_df = self.df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
        plt.title('Ma trận tương quan các đặc trưng')
        plt.tight_layout()
        plt.savefig('results/corr_heatmap.png')
        logging.info("Đã lưu heatmap tương quan tại results/corr_heatmap.png")
        return corr_matrix

    def visualize_bias_distribution(self):
        os.makedirs("results/plots/debiased", exist_ok=True)
        for attr in self.config.SENSITIVE_ATTRS:
            if attr not in self.df.columns:
                logging.warning(f"[visualize_bias_distribution] Skipping {attr} (not in dataframe columns)")
                continue
            plt.figure(figsize=(8, 5))
            sns.countplot(x=attr, data=self.df)
            plt.title(f'Phân bố thuộc tính: {attr}')
            plt.savefig(f'results/plots/debiased/distribution_{attr}.png')
            plt.close()

    def resample_and_balance(self):
        logging.info("Resample dữ liệu với SMOTE + Tomek links để cân bằng các lớp...")
        X = self.df.drop(columns=[self.config.TARGET])
        y = self.df[self.config.TARGET]
        for col in X.columns:
            if X[col].dtype == 'object' or str(X[col].dtype).startswith('category'):
                X[col] = pd.Categorical(X[col]).codes
        smt = SMOTETomek(sampling_strategy='auto', random_state=self.config.SEED)
        X_res, y_res = smt.fit_resample(X, y)
        df_res = pd.DataFrame(X_res, columns=X.columns)
        df_res[self.config.TARGET] = y_res
        logging.info(f"Đã resample: từ {len(self.df)} -> {len(df_res)} samples")
        return df_res

    def stratified_split(self):
        stratify_cols = self.df[self.config.SENSITIVE_ATTRS].astype(str).agg('_'.join, axis=1)
        X_train, X_test, y_train, y_test = train_test_split(
            self.df.drop(columns=[self.config.TARGET]), self.df[self.config.TARGET],
            test_size=self.config.TEST_SIZE, stratify=stratify_cols, random_state=self.config.SEED)
        return X_train, X_test, y_train, y_test

    def feature_engineering(self, corr_threshold=0.75):
        logging.info("Loại bỏ/biến đổi các đặc trưng có tương quan cao với thuộc tính nhạy cảm...")
        numeric_df = self.df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        high_corr = set()
        for attr in self.config.SENSITIVE_ATTRS:
            if attr in corr_matrix:
                corr = corr_matrix[attr].abs()
                to_remove = corr[corr > corr_threshold].index.tolist()
                high_corr.update(to_remove)
        features = [f for f in self.df.columns if f not in high_corr and f != self.config.TARGET]
        logging.info(f"Giữ lại {len(features)} đặc trưng sau khi loại tương quan cao")
        return self.df[features + [self.config.TARGET]]

# ======= GIAI ĐOẠN 2: ADVERSARIAL DEBIASING PyTorch =========

# --- GRL Layer ---
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None
def grad_reverse(x, alpha=1.0):
    return GradReverse.apply(x, alpha)

# --- PyTorch Dataset ---
class TabularDebiasDataset(Dataset):
    def __init__(self, X, y, sensitive, device='cpu'):
        self.X = torch.tensor(X.values, dtype=torch.float32).to(device)
        self.y = torch.tensor(y.values, dtype=torch.long).to(device)
        self.sensitive = torch.tensor(pd.Categorical(sensitive).codes, dtype=torch.long).to(device)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.sensitive[idx]

# --- Adversarial Debiasing Network ---
class AdversarialDebiasingNet(nn.Module):
    def __init__(self, in_dim, n_classes, n_sensitive, hidden=64):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        self.classifier = nn.Linear(hidden, n_classes)
        self.adv = nn.Linear(hidden, n_sensitive)
    def forward(self, x, alpha=1.0):
        feat = self.feature(x)
        y_pred = self.classifier(feat)
        rev_feat = grad_reverse(feat, alpha)
        adv_pred = self.adv(rev_feat)
        return y_pred, adv_pred

# --- Hàm train Adversarial Debiasing ---
def train_adversarial_debiasing(X_train, y_train, sensitive_train,
                                X_val, y_val, sensitive_val,
                                n_classes, n_sensitive,
                                epochs=20, lr=1e-3, batch_size=64,
                                lambda_fair=2.0, device='cuda'):
    dataset = TabularDebiasDataset(X_train, y_train, sensitive_train, device=device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    valset = TabularDebiasDataset(X_val, y_val, sensitive_val, device=device)
    valloader = DataLoader(valset, batch_size=batch_size)

    model = AdversarialDebiasingNet(X_train.shape[1], n_classes, n_sensitive).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    from tqdm import trange
    best_bal_acc = 0
    for epoch in trange(epochs, desc='[Adversarial Training] Epoch'):
        model.train()
        total_loss, total_main, total_adv = 0, 0, 0
        for Xb, yb, sb in loader:
            optimizer.zero_grad()
            y_pred, adv_pred = model(Xb)
            loss_main = criterion(y_pred, yb)
            loss_adv = criterion(adv_pred, sb)
            loss = loss_main + lambda_fair * loss_adv
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * Xb.size(0)
            total_main += loss_main.item() * Xb.size(0)
            total_adv += loss_adv.item() * Xb.size(0)
        # tqdm will handle progress, so no print here

        # Đánh giá validation
        model.eval()
        y_preds, y_trues = [], []
        with torch.no_grad():
            for Xb, yb, _ in valloader:
                y_pred, _ = model(Xb, alpha=0.0)
                y_hat = y_pred.argmax(1).cpu().numpy()
                y_preds.extend(y_hat)
                y_trues.extend(yb.cpu().numpy())
        bal_acc = balanced_accuracy_score(y_trues, y_preds)
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            torch.save(model.state_dict(), "checkpoints/debias_model.pt")
        # tqdm.set_postfix is not available in trange, so print val acc after loop if needed
    print(f"[Val] Best Balanced accuracy: {best_bal_acc:.4f}")

    model.load_state_dict(torch.load("checkpoints/debias_model.pt"))
    return model

# ========== Giai đoạn 3: Post-Processing Fine-tuning ===========
# ... (giữ nguyên class PostProcessor như trước) ...

class PostProcessor:
    def __init__(self, config):
        self.config = config

    def threshold_optimize(self, model, X, y, sensitive_features):
        thresh_opt = ThresholdOptimizer(
            estimator=model,
            constraints="equalized_odds",
            prefit=True
        )
        thresh_opt.fit(X, y, sensitive_features=sensitive_features)
        preds = thresh_opt.predict(X, sensitive_features=sensitive_features)
        logging.info("Đã tối ưu threshold với Equalized Odds")
        return preds, thresh_opt

    def calibration(self, model, X, y):
        from sklearn.calibration import CalibratedClassifierCV
        calibrator = CalibratedClassifierCV(model, cv=3)
        calibrator.fit(X, y)
        return calibrator

    def ensemble(self, models, X):
        preds = np.array([m.predict(X) for m in models])
        final = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=preds)
        return final

# ========== FairTrainer: Fairlearn Debiasing Wrapper ==========
class FairTrainer:
    def __init__(self, config):
        self.config = config

    def fairlearn_train(self, X, y, sensitive_features, algorithm='ExponentiatedGradient', constraint='DemographicParity'):
        if algorithm == 'ExponentiatedGradient':
            if constraint == 'DemographicParity':
                constraint_obj = DemographicParity()
            elif constraint == 'EqualizedOdds':
                constraint_obj = EqualizedOdds()
            else:
                raise ValueError(f"Unknown constraint: {constraint}")
            mitigator = ExponentiatedGradient(
                estimator=LogisticRegression(max_iter=1000),
                constraints=constraint_obj
                # random_state=self.config.SEED  <-- XÓA DÒNG NÀY
            )
        elif algorithm == 'GridSearch':
            if constraint == 'DemographicParity':
                constraint_obj = DemographicParity()
            elif constraint == 'EqualizedOdds':
                constraint_obj = EqualizedOdds()
            else:
                raise ValueError(f"Unknown constraint: {constraint}")
            mitigator = GridSearch(
                estimator=LogisticRegression(max_iter=1000),
                constraints=constraint_obj
                # random_state=self.config.SEED  <-- XÓA DÒNG NÀY
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        mitigator.fit(X, y, sensitive_features=sensitive_features)
        return mitigator

# ==================== Utility functions ====================
def plot_group_metrics(df, group_col, y_true, y_pred, out_path):
    report = classification_report(df[y_true], df[y_pred], output_dict=True)
    group_vals = df[group_col].unique()
    metrics = ['precision', 'recall', 'f1-score']
    plot_df = pd.DataFrame({m: [report[str(g)][m] if str(g) in report else 0 for g in group_vals] for m in metrics}, index=group_vals)
    plot_df.plot.bar(rot=0)
    plt.title(f'Metrics theo nhóm: {group_col}')
    plt.savefig(out_path)
    plt.close()

# =============== Hàm sinh dữ liệu synthetic để test ===============
def generate_synthetic_data(n_samples=3000, n_features=6, n_classes=2, seed=42):
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=4, n_redundant=2,
        n_clusters_per_class=1, n_classes=n_classes, weights=[0.5, 0.5],
        random_state=seed
    )
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(n_features)])
    df['target'] = y
    np.random.seed(seed)
    # Guarantee all classes for age (9) and race_7c (7)
    age_classes = ['0-2', '3-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70+']
    race_classes = ['White', 'Black', 'Latino_Hispanic', 'East_Asian', 'Southeast_Asian', 'Indian', 'Middle_Eastern']
    # Fill at least one of each class
    ages = np.random.choice(age_classes, size=n_samples - len(age_classes), replace=True)
    ages = np.concatenate([ages, np.array(age_classes)])
    races = np.random.choice(race_classes, size=n_samples - len(race_classes), replace=True)
    races = np.concatenate([races, np.array(race_classes)])
    np.random.shuffle(ages)
    np.random.shuffle(races)
    df['age'] = ages
    df['gender'] = np.random.choice(['M', 'F'], size=n_samples, p=[0.6, 0.4])
    df['race_7c'] = races
    return df

# ==================== MAIN PIPELINE ====================
def main():
    os.makedirs("results", exist_ok=True)
    config = Config()
    mlflow.set_experiment("Fairness_Debiasing_Demo")

    # --- Sinh dữ liệu synthetic và auditing ---
    df = generate_synthetic_data()
    auditor = DataAuditor(df, config)
    auditor.visualize_bias_distribution()
    bias_report = auditor.audit_bias()
    logging.info(f"[Bias Auditing] {bias_report}")
    corr = auditor.correlation_analysis()
    df_fe = auditor.feature_engineering()
    df_resampled = auditor.resample_and_balance()

    # --- Split data (stratified by all nhóm) ---
    X_train, X_test, y_train, y_test = auditor.stratified_split()
    sensitive_train = X_train[config.SENSITIVE_ATTRS]
    sensitive_test = X_test[config.SENSITIVE_ATTRS]

    # --- Encode categorical columns for Fairlearn (LogisticRegression requires numeric input) ---
    def encode_categorical(df):
        df = df.copy()
        for col in df.columns:
            if df[col].dtype == 'object' or str(df[col].dtype).startswith('category'):
                df[col] = pd.Categorical(df[col]).codes
        return df
    X_train_enc = encode_categorical(X_train)
    X_test_enc = encode_categorical(X_test)

    # --- 1. Fairlearn (classical) ---
    trainer = FairTrainer(config)
    mitigator = trainer.fairlearn_train(X_train_enc, y_train, sensitive_train[config.MAIN_SENSITIVE], algorithm='ExponentiatedGradient', constraint='DemographicParity')
    y_pred = mitigator.predict(X_test_enc)

    # --- 2. ADVERSARIAL DEBIASING PyTorch ---
    print('\n=== Training Adversarial DebiasingNet (PyTorch) ===')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    adv_model = train_adversarial_debiasing(
        X_train_enc, y_train, sensitive_train[config.MAIN_SENSITIVE],
        X_test_enc, y_test, sensitive_test[config.MAIN_SENSITIVE],
        n_classes=len(np.unique(y_train)),
        n_sensitive=len(np.unique(sensitive_train[config.MAIN_SENSITIVE])),
        epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, lambda_fair=config.LAMBDA_FAIR, device=device
    )
    # Dự đoán với model adversarial
    test_dataset = TabularDebiasDataset(X_test_enc, y_test, sensitive_test[config.MAIN_SENSITIVE], device=device)
    test_loader = DataLoader(test_dataset, batch_size=64)
    y_pred_adv, y_true_adv, group_adv = [], [], []
    adv_model.eval()
    with torch.no_grad():
        for Xb, yb, sb in test_loader:
            y_hat, _ = adv_model(Xb, alpha=0.0)
            y_pred_adv.extend(y_hat.argmax(1).cpu().numpy())
            y_true_adv.extend(yb.cpu().numpy())
            group_adv.extend(sb.cpu().numpy())

    # --- Post-processing: ThresholdOptimizer ---
    post = PostProcessor(config)
    y_post, thresh_opt = post.threshold_optimize(mitigator, X_test_enc, y_test, sensitive_test[config.MAIN_SENSITIVE])

    # --- Đánh giá & tracking: Classical (Fairlearn) ---
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    dp_diff = demographic_parity_difference(y_test, y_pred, sensitive_features=sensitive_test[config.MAIN_SENSITIVE])
    eo_diff = equalized_odds_difference(y_test, y_pred, sensitive_features=sensitive_test[config.MAIN_SENSITIVE])
    logging.info(f"[Fairlearn] Accuracy: {acc:.4f} | Balanced Accuracy: {bal_acc:.4f} | DP Diff: {dp_diff:.4f} | EO Diff: {eo_diff:.4f}")
    print("\n[Fairlearn Classification Report]\n", classification_report(y_test, y_pred))

    # --- Đánh giá & tracking: Adversarial Debiasing ---
    acc_adv = accuracy_score(y_true_adv, y_pred_adv)
    bal_acc_adv = balanced_accuracy_score(y_true_adv, y_pred_adv)
    dp_diff_adv = demographic_parity_difference(y_true_adv, y_pred_adv, sensitive_features=group_adv)
    eo_diff_adv = equalized_odds_difference(y_true_adv, y_pred_adv, sensitive_features=group_adv)
    logging.info(f"[Adversarial Debiasing] Accuracy: {acc_adv:.4f} | Balanced Accuracy: {bal_acc_adv:.4f} | DP Diff: {dp_diff_adv:.4f} | EO Diff: {eo_diff_adv:.4f}")
    print("\n[Adversarial Debiasing Classification Report]\n", classification_report(y_true_adv, y_pred_adv))

    # --- Lưu artifacts và report ---
    pd.DataFrame({'y_true': y_test, 'y_pred': y_pred, 'race': sensitive_test[config.MAIN_SENSITIVE]}).to_csv('results/test_predictions_fairlearn.csv', index=False)
    pd.DataFrame({'y_true': y_true_adv, 'y_pred': y_pred_adv, 'race': group_adv}).to_csv('results/test_predictions_adv.csv', index=False)
    plot_group_metrics(pd.DataFrame({'y_true': y_test, 'y_pred': y_pred, 'race': sensitive_test[config.MAIN_SENSITIVE]}), 'race', 'y_true', 'y_pred', 'results/plots/debiased/group_metrics_race_fairlearn.png')
    plot_group_metrics(pd.DataFrame({'y_true': y_true_adv, 'y_pred': y_pred_adv, 'race': group_adv}), 'race', 'y_true', 'y_pred', 'results/plots/debiased/group_metrics_race_adv.png')

    # --- MLflow tracking ---
    mlflow.log_metric('fairlearn_accuracy', acc)
    mlflow.log_metric('fairlearn_balanced_accuracy', bal_acc)
    mlflow.log_metric('fairlearn_dp_diff', dp_diff)
    mlflow.log_metric('fairlearn_eo_diff', eo_diff)
    mlflow.log_metric('adv_accuracy', acc_adv)
    mlflow.log_metric('adv_balanced_accuracy', bal_acc_adv)
    mlflow.log_metric('adv_dp_diff', dp_diff_adv)
    mlflow.log_metric('adv_eo_diff', eo_diff_adv)
    mlflow.log_artifact('results/test_predictions_fairlearn.csv')
    mlflow.log_artifact('results/test_predictions_adv.csv')
    mlflow.log_artifact('results/plots/debiased/group_metrics_race_fairlearn.png')
    mlflow.log_artifact('results/plots/debiased/group_metrics_race_adv.png')

    logging.info("=== Kết thúc pipeline debiasing đa chiều với adversarial branch ===")

if __name__ == '__main__':
    main()

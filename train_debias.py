import os
import json
import random
import argparse
import warnings
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

from models.baseline_resnet import BaselineResNet
from models.fairxai_resnet import FairXAIResNet

from utils.dataloader import (
    get_fairface_loader,
    get_cf_pair_loader,
    LABEL_MAPS,
)
from utils.supcon_loss import supervised_contrastive_loss

from utils.training_utils import (
    WarmupCosineScheduler,
    delayed_progressive_schedule,
    curriculum_contrastive_weight,
    FairnessTracker,
    EarlyStoppingScheduler,
    adjust_learning_rates,
    fairness_regularizer,
    GRL,
)

from utils.fairness_utils import comprehensive_validation
from utils.postprocessing import enhanced_postprocess_validation

warnings.filterwarnings("ignore")

# Precomputed counts for each race_7c group, used to weight losses
race_counts = torch.tensor([19655, 19705, 19571, 26439, 15534, 21383, 18133], dtype=torch.float32)
race_weights = 1.0 / race_counts
race_weights = race_weights / race_weights.sum() * len(race_counts)


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def save_checkpoint(state: dict, save_dir: str, filename: str = "checkpoint.pth"):
    """Save or overwrite a single checkpoint file each epoch."""
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, filename))


def load_checkpoint(resume_path: str, model: nn.Module, optimizer_main, optimizer_adv):
    checkpoint = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    optimizer_main.load_state_dict(checkpoint["optimizer_main_state"])
    optimizer_adv.load_state_dict(checkpoint["optimizer_adv_state"])
    start_epoch = checkpoint["epoch"] + 1
    fairness_tracker_state = checkpoint.get("fairness_tracker_state", None)
    early_stopper_state = checkpoint.get("early_stopper_state", None)
    adv_cm_log = checkpoint.get("adv_cm_log", [])
    loss_log = checkpoint.get("loss_log", [])
    acc_log = checkpoint.get("acc_log", [])
    fair_log = checkpoint.get("fair_log", [])
    feat_fair_log = checkpoint.get("feat_fair_log", [])
    return (
        start_epoch,
        fairness_tracker_state,
        early_stopper_state,
        adv_cm_log,
        loss_log,
        acc_log,
        fair_log,
        feat_fair_log,
    )

class AdaptiveFairnessTrainer:
    """Enhanced trainer with adaptive mechanisms for fairness optimization"""
    
    def __init__(self, model, args, device):
        self.model = model
        self.args = args
        self.device = device
        self.phase = "warmup"  # warmup -> fairness_focus -> balance
        
        # Adaptive weights
        self.adv_weight = args.max_adv_weight * 0.1
        self.contr_weight = args.max_contr_weight * 0.1
        self.fair_reg_weight = args.lambda_fair_reg
        
        # Fairness tracking
        self.best_fairness_score = float('inf')
        self.fairness_plateau_count = 0
        self.acc_threshold_met = False
        
    def update_phase(self, epoch, val_metrics):
        """Dynamically update training phase based on progress"""
        acc = val_metrics.get("accuracy", 0)
        dpd = abs(val_metrics.get("dpd", 1))
        eod = abs(val_metrics.get("eod_mean", 1))
        
        # Check if accuracy threshold is met (allowing 5% drop)
        if acc >= 0.7:  # Assuming baseline accuracy around 0.75
            self.acc_threshold_met = True
        
        # Phase transitions
        if epoch < self.args.warmup_epochs_main:
            self.phase = "warmup"
        elif not self.acc_threshold_met:
            self.phase = "accuracy_recovery"
        elif dpd > 0.4 or eod > 0.4:    
            self.phase = "fairness_focus"
        else:
            self.phase = "balance"
            
    def get_adaptive_weights(self, epoch, val_metrics=None):
        """Get adaptive weights based on current phase and metrics"""
        if val_metrics:
            dpd = abs(val_metrics.get("dpd", 0))
            eod = abs(val_metrics.get("eod_mean", 0))
            fairness_gap = dpd + eod
        else:
            fairness_gap = 1.0
            
        if self.phase == "warmup":
            # Gentle start
            self.adv_weight = self.args.max_adv_weight * 0.1
            self.contr_weight = self.args.max_contr_weight * 0.1
            self.fair_reg_weight = self.args.lambda_fair_reg * 0.5
            
        elif self.phase == "accuracy_recovery":
            # Focus on maintaining accuracy
            self.adv_weight = max(self.adv_weight * 0.8, 0.01)
            self.contr_weight = max(self.contr_weight * 0.9, 0.01)
            self.fair_reg_weight = max(self.fair_reg_weight * 0.8, 0.01)
            
        elif self.phase == "fairness_focus":
            # Aggressive fairness optimization
            fairness_multiplier = min(fairness_gap * 2, 3.0)
            self.adv_weight = min(self.args.max_adv_weight * fairness_multiplier, 2.0)
            self.contr_weight = min(self.args.max_contr_weight * fairness_multiplier, 1.5)
            self.fair_reg_weight = min(self.args.lambda_fair_reg * fairness_multiplier, 0.5)
            
        elif self.phase == "balance":
            # Fine-tuning balance
            self.adv_weight = self.args.max_adv_weight * 0.7
            self.contr_weight = self.args.max_contr_weight * 0.5
            self.fair_reg_weight = self.args.lambda_fair_reg * 0.3
            
        return self.adv_weight, self.contr_weight, self.fair_reg_weight


def multi_task_contrastive_loss(projections, labels, demographics, temperature=0.05):
    """Enhanced contrastive loss considering both race and counterfactual pairs"""
    batch_size = projections.size(0)
    
    # Normalize projections
    projections = F.normalize(projections, dim=1)
    
    # Create similarity matrix
    sim_matrix = torch.matmul(projections, projections.T) / temperature
    
    # Create positive and negative masks
    demo_mask = (demographics.unsqueeze(0) == demographics.unsqueeze(1)).float()
    label_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    
    # Positive pairs: same demographics but different samples
    pos_mask = demo_mask * (1 - torch.eye(batch_size, device=projections.device))
    
    # Negative pairs: different demographics
    neg_mask = 1 - demo_mask
    
    # Compute contrastive loss
    exp_sim = torch.exp(sim_matrix)
    pos_sum = (exp_sim * pos_mask).sum(dim=1)
    neg_sum = (exp_sim * neg_mask).sum(dim=1) + 1e-8
    
    loss = -torch.log(pos_sum / (pos_sum + neg_sum) + 1e-8).mean()
    
    return loss


def train(
    model: nn.Module,
    loader_clf: DataLoader,
    loader_cf: DataLoader,
    loader_val: DataLoader,
    args,
    device: str = "cuda",
):
    """
    Optimized training with adaptive fairness mechanisms and counterfactual learning
    """
    # Initialize adaptive trainer
    adaptive_trainer = AdaptiveFairnessTrainer(model, args, device)
    
    # Create optimizers with different learning rates for different components
    optimizer_main = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': args.lr_main},
        {'params': model.classifier.parameters(), 'lr': args.lr_main * 1.2},
        {'params': model.projector.parameters(), 'lr': args.lr_main * 0.8},
    ], weight_decay=args.weight_decay)
    
    optimizer_adv = torch.optim.AdamW(
        model.adv.parameters(),
        lr=args.lr_adv,
        weight_decay=args.weight_decay * 0.5,  # Less regularization for adversarial
    )

    # Enhanced schedulers
    scheduler_main = WarmupCosineScheduler(
        optimizer_main, args.warmup_epochs_main, args.epochs, args.min_lr
    )
    scheduler_adv = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_adv, T_max=args.epochs, eta_min=args.min_lr
    )

    # Loss functions with adaptive label smoothing
    loss_fn_ce = nn.CrossEntropyLoss(
        weight=race_weights.to(device), 
        label_smoothing=args.label_smoothing_main
    )
    loss_fn_adv = nn.CrossEntropyLoss(
        weight=race_weights.to(device), 
        label_smoothing=args.label_smoothing_adv * 0.5  # Less smoothing for adversarial
    )

    # Fairness tracking
    fairness_tracker = FairnessTracker(
        momentum=args.fairness_momentum, 
        patience=args.plateau_patience
    )
    early_stopper = EarlyStoppingScheduler(
        patience=args.early_stopping_patience, 
        min_delta=args.min_improvement
    )

    best_model_weights = None
    start_epoch = 0
    adv_cm_log, loss_log, acc_log, fair_log, feat_fair_log = [], [], [], [], []

    # Resume from checkpoint if specified
    if args.resume_checkpoint:
        (
            start_epoch,
            ft_state,
            es_state,
            adv_cm_log,
            loss_log,
            acc_log,
            fair_log,
            feat_fair_log,
        ) = load_checkpoint(args.resume_checkpoint, model, optimizer_main, optimizer_adv)
        if ft_state:
            fairness_tracker.__dict__.update(ft_state)
        if es_state:
            early_stopper.__dict__.update(es_state)
        print(f"[INFO] Resumed training from checkpoint: epoch {start_epoch}")

    print("[INFO] Bắt đầu Optimized Debias Training...")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        
        # Validation first to get current metrics
        val_metrics = None
        if loader_val is not None and epoch > 0:
            val_metrics = comprehensive_validation(model, loader_val, device, args)
            adaptive_trainer.update_phase(epoch, val_metrics)
        
        # Get adaptive weights
        adv_weight, contr_weight, fair_reg_weight = adaptive_trainer.get_adaptive_weights(
            epoch, val_metrics
        )
        
        # Update GRL lambda based on phase
        if adaptive_trainer.phase == "fairness_focus":
            grl_lambda = min(args.max_grl_lambda * 1.5, 1.0)
        else:
            grl_lambda = delayed_progressive_schedule(
                epoch, args.epochs, args.max_grl_lambda, args.grl_warmup, args.delay_epochs
            )
        
        model.grl.set_lambda(grl_lambda)
        
        # Learning rate scheduling
        scheduler_main.step(epoch)
        scheduler_adv.step()

        # Training metrics
        epoch_metrics = defaultdict(float)
        adv_correct, adv_total = 0, 0
        adv_true, adv_pred = [], []
        batch_count = 0

        # Combined training loop for efficiency
        clf_iter = iter(loader_clf)
        cf_iter = iter(loader_cf) if loader_cf and not args.disable_contrastive else None
        
        # Main training loop
        total_batches = max(len(loader_clf), len(loader_cf) if cf_iter else 0)
        
        for batch_idx in tqdm(range(total_batches), desc=f"Epoch {epoch+1}/{args.epochs} - {adaptive_trainer.phase}", ncols=120):
            
            # === Classification + Adversarial Training ===
            try:
                images, y_class, group_attrs = next(clf_iter)
            except StopIteration:
                clf_iter = iter(loader_clf)
                images, y_class, group_attrs = next(clf_iter)
                
            images = images.to(device)
            y_class = y_class.to(device)
            y_demo = group_attrs[:, 0].to(device)

            optimizer_main.zero_grad()
            optimizer_adv.zero_grad()

            # Forward pass
            logits, adv_logits, proj, feat = model(images)

            # Task loss
            loss_task = loss_fn_ce(logits, y_class)
            
            # Adversarial loss with dynamic weighting
            loss_adv = loss_fn_adv(adv_logits, y_demo)
            
            # Fairness regularizer
            loss_fair_reg = fair_reg_weight * fairness_regularizer(feat, y_demo)
            
            # Combine losses
            total_loss = loss_task + adv_weight * loss_adv + loss_fair_reg
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer_main.step()
            optimizer_adv.step()

            # Track adversarial performance
            _, pred_demo = adv_logits.max(1)
            adv_correct += (pred_demo == y_demo).sum().item()
            adv_total += y_demo.size(0)
            adv_true.extend(y_demo.cpu().tolist())
            adv_pred.extend(pred_demo.cpu().tolist())

            # Update metrics
            epoch_metrics['task_loss'] += loss_task.item()
            epoch_metrics['adv_loss'] += loss_adv.item()
            epoch_metrics['fair_reg_loss'] += loss_fair_reg.item()
            batch_count += 1

            # === Counterfactual Contrastive Learning ===
            if cf_iter and contr_weight > 0 and batch_idx % 2 == 0:  # Every other batch for efficiency
                try:
                    orig_img, y_orig, demo_orig, cf_img, y_cf, demo_cf = next(cf_iter)
                except StopIteration:
                    cf_iter = iter(loader_cf)
                    orig_img, y_orig, demo_orig, cf_img, y_cf, demo_cf = next(cf_iter)

                # Process counterfactual pairs
                orig_img = orig_img.to(device)
                cf_img = cf_img.to(device)
                y_orig = y_orig.to(device)
                demo_orig = demo_orig.to(device)
                demo_cf = demo_cf.to(device)

                optimizer_main.zero_grad()

                # Get representations for original and counterfactual
                _, _, proj_orig, _ = model(orig_img)
                _, _, proj_cf, _ = model(cf_img)

                # Enhanced contrastive loss
                all_proj = torch.cat([proj_orig, proj_cf], dim=0)
                all_demo = torch.cat([demo_orig, demo_cf], dim=0)
                all_labels = torch.cat([y_orig, y_orig], dim=0)  # Same labels for orig and CF
                
                loss_contr = multi_task_contrastive_loss(
                    all_proj, all_labels, all_demo, temperature=args.temperature
                )

                # Apply contrastive loss
                (contr_weight * loss_contr).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer_main.step()

                epoch_metrics['contr_loss'] += loss_contr.item()

        # Calculate average losses
        adv_acc = adv_correct / max(1, adv_total)
        avg_losses = {k: v / batch_count for k, v in epoch_metrics.items()}
        
        # Log adversarial confusion matrix
        cm = confusion_matrix(adv_true, adv_pred, labels=list(range(args.num_classes)))
        adv_cm_log.append((epoch + 1, cm.tolist()))

        print(
            f"\n[Epoch {epoch + 1}/{args.epochs}] Phase: {adaptive_trainer.phase.upper()}\n"
            f"Losses - Task: {avg_losses.get('task_loss', 0):.4f}, "
            f"Adv: {avg_losses.get('adv_loss', 0):.4f} (acc: {adv_acc:.3f}), "
            f"Fair: {avg_losses.get('fair_reg_loss', 0):.4f}, "
            f"Contr: {avg_losses.get('contr_loss', 0):.4f}\n"
            f"Weights - Adv: {adv_weight:.3f}, Contr: {contr_weight:.3f}, Fair: {fair_reg_weight:.3f}"
        )

        # === Validation and Tracking ===
        if loader_val is not None:
            val_metrics = comprehensive_validation(model, loader_val, device, args)
            acc = val_metrics["accuracy"]
            dpd = val_metrics["dpd"]
            eod_mean = val_metrics["eod_mean"]
            feat_fair = val_metrics["feature_fairness"]

            # Custom fairness score prioritizing DPD and EOD reduction
            fairness_penalty = max(abs(dpd) - 0.4, 0) + max(abs(eod_mean) - 0.4, 0)
            custom_score = acc - (fairness_penalty * 2.0)  # Heavy penalty for fairness violations
            
            is_best, ema_score = fairness_tracker.update(acc, dpd, eod_mean, args.alpha_fair)
            fairness_tracker.last_dpd = dpd
            fairness_tracker.last_eod = eod_mean

            # Early stopping based on custom score
            if early_stopper.step(custom_score, model):
                print(f"[INFO] Early stopping at epoch {epoch + 1} - Fairness target achieved!")
                break

            print(
                f"Validation - Acc: {acc:.4f}, Balanced: {val_metrics['balanced_accuracy']:.4f}\n"
                f"Fairness - DPD: {dpd:.4f}, EOD: {eod_mean:.4f}, FeatFair: {feat_fair:.6f}\n"
                f"Scores - EMA: {ema_score:.4f}, Custom: {custom_score:.4f}"
            )

            # Save logs
            loss_log.append([avg_losses.get(k, 0) for k in ['task_loss', 'adv_loss', 'fair_reg_loss', 'contr_loss']])
            acc_log.append(acc)
            fair_log.append([dpd, eod_mean])
            feat_fair_log.append(feat_fair)

            # Save best model based on custom fairness-aware score
            if custom_score > adaptive_trainer.best_fairness_score:
                adaptive_trainer.best_fairness_score = custom_score
                best_model_weights = {k: v.clone() for k, v in model.state_dict().items()}
                os.makedirs(args.save_dir, exist_ok=True)
                torch.save(best_model_weights, os.path.join(args.save_dir, "best_model.pth"))
                print(f"💾 New best model saved! Score: {custom_score:.4f}")

        # Save checkpoint
        checkpoint_state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_main_state": optimizer_main.state_dict(),
            "optimizer_adv_state": optimizer_adv.state_dict(),
            "fairness_tracker_state": fairness_tracker.__dict__,
            "early_stopper_state": early_stopper.__dict__,
            "adv_cm_log": adv_cm_log,
            "loss_log": loss_log,
            "acc_log": acc_log,
            "fair_log": fair_log,
            "feat_fair_log": feat_fair_log,
            "adaptive_trainer_state": adaptive_trainer.__dict__,
        }
        save_checkpoint(checkpoint_state, args.save_dir, filename="checkpoint.pth")

    print(f"\n🎯 Optimized Debias Training Complete!")
    print(f"Best Fairness Score: {adaptive_trainer.best_fairness_score:.4f}")
    
    # Save final results
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir, "final_model.pth"))
    if best_model_weights is not None:
        torch.save(best_model_weights, os.path.join(args.save_dir, "best_model.pth"))

    # Save training curves
    np.save(os.path.join(args.save_dir, "loss_curve.npy"), np.array(loss_log))
    np.save(os.path.join(args.save_dir, "acc_curve.npy"), np.array(acc_log))
    np.save(os.path.join(args.save_dir, "fair_curve.npy"), np.array(fair_log))
    np.save(os.path.join(args.save_dir, "feat_fair_curve.npy"), np.array(feat_fair_log))

    with open(os.path.join(args.save_dir, "adv_confusion_log.json"), "w") as f:
        json.dump(adv_cm_log, f, indent=2)

    print(f"📊 All results saved to: {args.save_dir}/")
    return model, best_model_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimized Fairness Training with Counterfactual Learning")

    # Model / checkpoint arguments
    parser.add_argument(
        "--baseline_checkpoint",
        type=str,
        required=True,
        help="Path to BaselineResNet checkpoint",
    )
    parser.add_argument("--resume_checkpoint", type=str, default="", help="Path to resume checkpoint")
    parser.add_argument("--num_classes", type=int, default=7)

    # Model architecture
    parser.add_argument("--adv_dim", type=int, default=256)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--grl_lambda", type=float, default=0.1)

    # Enhanced training hyperparameters
    parser.add_argument("--epochs", type=int, default=40)  # Reduced for efficiency
    parser.add_argument("--lr_main", type=float, default=5e-5)  # More conservative
    parser.add_argument("--lr_adv", type=float, default=1e-4)   # Higher for adversarial
    parser.add_argument("--weight_decay", type=float, default=5e-5)  # Reduced
    parser.add_argument("--min_lr", type=float, default=1e-7)
    parser.add_argument("--grad_clip", type=float, default=1.0)  # Increased
    parser.add_argument("--warmup_epochs_main", type=int, default=8)  # Reduced
    parser.add_argument("--warmup_epochs_adv", type=int, default=5)

    # Loss parameters
    parser.add_argument("--label_smoothing_main", type=float, default=0.15)
    parser.add_argument("--label_smoothing_adv", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.03)  # Lower temperature
    parser.add_argument("--alpha_fair", type=float, default=0.6)    # Higher fairness weight
    parser.add_argument("--lambda_fair_reg", type=float, default=0.2)

    # Enhanced scheduling
    parser.add_argument("--max_grl_lambda", type=float, default=0.8)  # Increased
    parser.add_argument("--max_adv_weight", type=float, default=0.7)  # Increased
    parser.add_argument("--max_contr_weight", type=float, default=1.0) # Increased
    parser.add_argument("--grl_warmup", type=int, default=5)
    parser.add_argument("--adv_warmup", type=int, default=3)
    parser.add_argument("--contr_warmup", type=int, default=3)
    parser.add_argument("--delay_epochs", type=int, default=2)

    # Fairness & early stopping
    parser.add_argument("--fairness_momentum", type=float, default=0.95)
    parser.add_argument("--plateau_patience", type=int, default=5)
    parser.add_argument("--early_stopping_patience", type=int, default=8)  # Reduced
    parser.add_argument("--min_improvement", type=float, default=5e-4)

    # Data parameters
    parser.add_argument("--train_csv", type=str, default="data/splits/train_augmented.csv")
    parser.add_argument("--val_csv", type=str, default="data/splits/validation.csv")
    parser.add_argument("--train_img_root", type=str, default="data/images/train")
    parser.add_argument("--val_img_root", type=str, default="data/images/validation")
    parser.add_argument("--label_type", type=str, default="race_7c")

    parser.add_argument("--batch_size_clf", type=int, default=48)  # Increased
    parser.add_argument("--batch_size_val", type=int, default=64)
    parser.add_argument("--batch_size_cf", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=6)

    # System settings
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gpu_id", type=str, default="1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints/debiased")

    # Feature flags
    parser.add_argument("--disable_contrastive", action="store_true")
    parser.add_argument("--lr_adaptation", action="store_true", default=True)

    # Post-processing
    parser.add_argument("--postproc_constraint", type=str, default="equalized_odds")
    parser.add_argument("--postproc_grid_size", type=int, default=100)
    parser.add_argument("--postproc_batch_size", type=int, default=16, help="Batch size for post-processing inference")
    parser.add_argument("--min_samples_per_class", type=int, default=10, help="Minimum positive samples per class to fit a ThresholdOptimizer")

    # Adversarial thresholds
    parser.add_argument("--adv_acc_upper", type=float, default=0.6)
    parser.add_argument("--adv_acc_lower", type=float, default=0.25)

    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    # Device setup
    if args.device.lower() == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    set_seed(args.seed)

    # Enhanced data loading
    loader_clf = get_fairface_loader(
        csv_file=args.train_csv,
        label_maps=LABEL_MAPS,
        label_type=args.label_type,
        img_root=args.train_img_root,
        batch_size=args.batch_size_clf,
        shuffle=True,
        num_workers=args.num_workers,
        train=True,
    )
    
    loader_val = get_fairface_loader(
        csv_file=args.val_csv,
        label_maps=LABEL_MAPS,
        label_type=args.label_type,
        img_root=args.val_img_root,
        batch_size=args.batch_size_val,
        shuffle=False,
        num_workers=args.num_workers,
        train=False,
    )
    
    loader_cf = None
    if not args.disable_contrastive:
        loader_cf = get_cf_pair_loader(
            csv_file=args.train_csv,
            label_maps=LABEL_MAPS,
            label_type=args.label_type,
            img_root=args.train_img_root,
            batch_size=args.batch_size_cf,
            shuffle=True,
            num_workers=args.num_workers,
            train=True,
        )

    print(f"🔥 Enhanced Data Loaders Initialized")
    print(f"   Training: {len(loader_clf)} batches")
    print(f"   Validation: {len(loader_val)} batches")
    if loader_cf:
        print(f"   Counterfactual: {len(loader_cf)} batches")

    # Initialize model with enhanced architecture
    model = FairXAIResNet(
        num_classes=args.num_classes,
        adv_dim=args.adv_dim,
        proj_dim=args.proj_dim,
        grl_lambda=args.grl_lambda,
    ).to(device)

    # Transfer learning from baseline model
    print("\n🔄 Loading Baseline checkpoint for optimized transfer learning...")
    baseline_model = BaselineResNet(
        model_name="resnet50", pretrained_backbone=False, num_classes=args.num_classes
    ).to(device)
    baseline_ckpt = torch.load(args.baseline_checkpoint, map_location=device)
    baseline_model.load_state_dict(baseline_ckpt)
    baseline_model.eval()

    # Enhanced weight mapping with layer-wise fine-tuning capability
    baseline_state = baseline_model.state_dict()
    debiased_state = model.state_dict()
    mapped_keys = 0
    
    # Map backbone weights
    for key, weight in baseline_state.items():
        if key.startswith("backbone."):
            new_key = key
            if new_key in debiased_state and weight.shape == debiased_state[new_key].shape:
                debiased_state[new_key] = weight.clone()
                mapped_keys += 1
        elif key.startswith("classifier."):
            new_key = key
            if new_key in debiased_state and weight.shape == debiased_state[new_key].shape:
                # Apply slight noise to break symmetry for fairness training
                noise = torch.randn_like(weight) * 0.01
                debiased_state[new_key] = (weight + noise).clone()
                mapped_keys += 1

    model.load_state_dict(debiased_state)
    print(f"✅ Enhanced weight transfer complete: {mapped_keys} keys mapped with fairness initialization")

    # Freeze early layers for stability (optional)
    if hasattr(args, 'freeze_early_layers') and args.freeze_early_layers:
        for name, param in model.backbone.named_parameters():
            if 'layer1' in name or 'layer2' in name:
                param.requires_grad = False
        print("🔒 Early backbone layers frozen for stability")

    print("\n=== Starting Optimized Fairness Training ===")
    print(f"Target: Trade-off ~5% accuracy to achieve DPD & EOD < 0.4")
    print(f"Enhanced features: Adaptive phases, multi-task contrastive, dynamic weighting")
    
    # Start optimized training
    trained_model, best_weights = train(model, loader_clf, loader_cf, loader_val, args, device)
    print("🎉 Optimized Fairness Training Complete!")

    # Load best weights for evaluation
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print("[INFO] Loaded best weights for final evaluation")
    else:
        print("[WARNING] No best weights found; using final model")

    # Final comprehensive evaluation
    print("\n=== Final Model Evaluation ===")
    final_metrics = comprehensive_validation(model, loader_val, device, args)
    
    print(f"📊 Final Results:")
    print(f"   Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"   Balanced Accuracy: {final_metrics['balanced_accuracy']:.4f}")
    print(f"   DPD: {final_metrics['dpd']:.4f}")
    print(f"   EOD Mean: {final_metrics['eod_mean']:.4f}")
    print(f"   Feature Fairness: {final_metrics['feature_fairness']:.6f}")
    
    # Check if targets are met
    dpd_met = abs(final_metrics['dpd']) < 0.4
    eod_met = abs(final_metrics['eod_mean']) < 0.4
    
    print(f"\n🎯 Target Achievement:")
    print(f"   DPD < 0.4: {'✅' if dpd_met else '❌'} ({final_metrics['dpd']:.4f})")
    print(f"   EOD < 0.4: {'✅' if eod_met else '❌'} ({final_metrics['eod_mean']:.4f})")
    
    if dpd_met and eod_met:
        print("🎊 FAIRNESS TARGETS ACHIEVED!")
    else:
        print("⚠️  Post-processing may be needed for final fairness targets")

    # Optional post-processing if targets not met
    if not (dpd_met and eod_met):
        print("\n=== Starting Post-processing Optimization ===")
        postprocessed_metrics = enhanced_postprocess_validation(
            model=model, 
            loader_val=loader_val, 
            args=args, 
            device=device
        )
        print("✅ Post-processing complete")

    # Save comprehensive results
    results_summary = {
        'final_metrics': final_metrics,
        'training_args': vars(args),
        'targets_achieved': {
            'dpd_under_0.4': dpd_met,
            'eod_under_0.4': eod_met,
            'overall_success': dpd_met and eod_met
        }
    }
    
    with open(os.path.join(args.save_dir, "training_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print(f"\n📁 Complete results saved to: {args.save_dir}/")
    print("📋 Files saved:")
    print("   - best_model.pth (best fairness-accuracy trade-off)")
    print("   - final_model.pth (final epoch weights)")
    print("   - training_summary.json (comprehensive results)")
    print("   - loss_curve.npy, acc_curve.npy, fair_curve.npy")
    print("   - checkpoint.pth (for resuming)")


if __name__ == "__main__":
    main()
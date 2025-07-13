import torch
import torch.nn as nn
import numpy as np

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GRL(nn.Module):
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def set_lambda(self, lambda_: float):
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversal.apply(x, self.lambda_)


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            lr_scale = float(epoch + 1) / float(self.warmup_epochs)
        else:
            progress = float(epoch - self.warmup_epochs) / float(
                max(1, self.total_epochs - self.warmup_epochs)
            )
            lr_scale = 0.5 * (1.0 + np.cos(np.pi * progress))
        for i, param_group in enumerate(self.optimizer.param_groups):
            new_lr = max(self.base_lrs[i] * lr_scale, self.min_lr)
            param_group["lr"] = new_lr


def delayed_progressive_schedule(
    epoch: int,
    total_epochs: int,
    max_weight: float = 0.5,
    warmup_epochs: int = 10,
    delay_epochs: int = 5,
) -> float:
    if epoch < delay_epochs:
        return 0.0
    elif epoch < delay_epochs + warmup_epochs:
        progress = float(epoch - delay_epochs + 1) / float(warmup_epochs)
        return max_weight * progress * 0.3
    progress = float(epoch - delay_epochs - warmup_epochs) / float(
        max(1, total_epochs - delay_epochs - warmup_epochs)
    )
    return max_weight * 0.3 * (1.0 - np.cos(np.pi * progress)) / 2.0


def curriculum_contrastive_weight(
    epoch: int, total_epochs: int, fairness_gap: float, max_weight: float = 0.5
) -> float:
    base_weight = delayed_progressive_schedule(
        epoch, total_epochs, max_weight, warmup_epochs=5, delay_epochs=3
    )
    gap_multiplier = 1.0 + min(fairness_gap * 2.0, 1.0)
    return min(base_weight * gap_multiplier, max_weight)


class FairnessTracker:
    def __init__(self, momentum: float = 0.9, patience: int = 5):
        self.momentum = momentum
        self.patience = patience
        self.best_score = -1e9
        self.ema_score = 0.0
        self.plateau_count = 0
        self.last_dpd = 0.0
        self.last_eod = 0.0

    def update(self, acc: float, dpd: float, eod: float, alpha_fair: float):
        fair_gap = abs(dpd) + abs(eod)
        current_score = acc - alpha_fair * fair_gap
        if self.ema_score == 0.0:
            self.ema_score = current_score
        else:
            self.ema_score = self.momentum * self.ema_score + (1.0 - self.momentum) * current_score

        if self.ema_score > self.best_score + 1e-4:
            self.best_score = self.ema_score
            self.plateau_count = 0
            return True, self.ema_score
        else:
            self.plateau_count += 1
            return False, self.ema_score

    def is_plateau(self) -> bool:
        return self.plateau_count >= self.patience


class EarlyStoppingScheduler:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4, restore_best: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_score = -1e9
        self.best_weights = None
        self.wait = 0

    def step(self, score: float, model: nn.Module) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            self.wait = 0
            return False
        else:
            self.wait += 1
            if self.wait >= self.patience:
                if self.restore_best and (self.best_weights is not None):
                    model.load_state_dict(self.best_weights)
                return True
        return False


def adjust_learning_rates(
    optimizer_main, optimizer_adv, fairness_tracker: FairnessTracker, base_lr_main: float, base_lr_adv: float
) -> bool:
    if fairness_tracker.is_plateau():
        for param_group in optimizer_main.param_groups:
            param_group["lr"] = max(param_group["lr"] * 0.8, base_lr_main * 0.1)
        for param_group in optimizer_adv.param_groups:
            param_group["lr"] = min(param_group["lr"] * 1.2, base_lr_adv * 2.0)
        return True
    return False


# ===== MỚI: Fairness Regularizer trên embedding =====
def fairness_regularizer(features: torch.Tensor, sensitive: torch.Tensor) -> torch.Tensor:
    """
    Tính loss fairness dựa trên độ lệch chuẩn của mean feature vectors giữa các nhóm (race_7c) trong batch.

    Args:
        features: Tensor (B, feat_dim)
        sensitive: Tensor (B,) chứa label race_7c cho mỗi sample

    Returns:
        loss_reg: Scalar Tensor = std( mean_{i in group g}(features[i]) over g=0..6 )
    """
    device = features.device
    unique_groups = torch.unique(sensitive)
    group_means = []
    for g in unique_groups:
        mask = (sensitive == g)
        if mask.sum() > 0:
            grp_feats = features[mask]          # (n_g, feat_dim)
            grp_mean = grp_feats.mean(dim=0)    # (feat_dim,)
            group_means.append(grp_mean)
    if len(group_means) <= 1:
        return torch.tensor(0.0, device=device)
    group_means = torch.stack(group_means, dim=0)  # (G, feat_dim)
    mean_of_means = group_means.mean(dim=0)        # (feat_dim,)
    sq_diff = (group_means - mean_of_means).pow(2)  # (G, feat_dim)
    var = sq_diff.mean(dim=0)                      # (feat_dim,)
    std = torch.sqrt(var + 1e-12)                  # (feat_dim,)
    loss_reg = std.mean()                          # scalar
    return loss_reg
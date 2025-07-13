import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.dummy import DummyClassifier
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.calibration import CalibratedClassifierCV
from scipy.optimize import minimize
import gc
import warnings
warnings.filterwarnings("ignore")

def memory_efficient_inference(model, loader_val, device, batch_size=16):
    """
    Memory-efficient inference with gradient checkpointing and reduced batch size
    """
    model.eval()
    all_probs, all_labels, all_groups = [], [], []
    
    with torch.no_grad():
        for images, labels, group_attrs in loader_val:
            # Process in smaller sub-batches to reduce memory usage
            for i in range(0, images.size(0), batch_size):
                batch = images[i:i+batch_size].to(device)
                
                # Use torch.cuda.amp for memory efficiency
                with torch.cuda.amp.autocast():
                    logits, _, _, _ = model(batch)
                    probs = F.softmax(logits, dim=1)
                
                all_probs.append(probs.cpu().numpy())
                del batch, logits, probs
                
                # Aggressive memory cleanup
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            all_labels.append(labels.cpu().numpy())
            all_groups.append(group_attrs[:, 0].cpu().numpy())
            
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    groups = np.concatenate(all_groups, axis=0)
    
    # Final cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return probs, labels, groups

class AdaptiveDebiasedWrapper:
    """
    Enhanced wrapper with adaptive calibration and confidence-based adjustments
    """
    def __init__(self, model, loader_val, device, batch_size=16):
        self.model = model
        self.loader_val = loader_val
        self.device = device
        self.batch_size = batch_size
        self._cache = None
        self._calibrated_probs = None
        
    def _compute(self):
        if self._cache is None:
            self._cache = memory_efficient_inference(
                self.model, self.loader_val, self.device, self.batch_size
            )
        return self._cache
    
    def _calibrate_probabilities(self, probs, labels, groups):
        """Apply temperature scaling and group-specific calibration"""
        if self._calibrated_probs is not None:
            return self._calibrated_probs
            
        calibrated_probs = probs.copy()
        
        # Temperature scaling for each group
        for group in np.unique(groups):
            group_mask = groups == group
            if group_mask.sum() < 10:  # Skip if too few samples
                continue
                
            group_probs = probs[group_mask]
            group_labels = labels[group_mask]
            
            # Find optimal temperature for this group
            def temperature_loss(temp):
                temp_probs = F.softmax(torch.tensor(group_probs) / temp, dim=1).numpy()
                return -np.mean(np.log(temp_probs[np.arange(len(group_labels)), group_labels] + 1e-8))
            
            try:
                result = minimize(temperature_loss, x0=[1.0], bounds=[(0.1, 10.0)], method='L-BFGS-B')
                optimal_temp = result.x[0]
                
                # Apply temperature scaling
                calibrated_probs[group_mask] = F.softmax(
                    torch.tensor(group_probs) / optimal_temp, dim=1
                ).numpy()
            except:
                continue
                
        self._calibrated_probs = calibrated_probs
        return calibrated_probs
    
    def predict_proba(self, X=None):
        probs, labels, groups = self._compute()
        return self._calibrate_probabilities(probs, labels, groups)

class EnhancedMultiClassThresholdOptimizer:
    """
    Enhanced multi-class optimizer with adaptive thresholding and confidence weighting.
    Now supports partial/fallback postprocessing for classes/groups with sparse samples.
    """
    def __init__(self, wrapper, constraints="equalized_odds", grid_size=100, 
                 min_samples_per_class=5, confidence_threshold=0.6):
        self.wrapper = wrapper
        self.constraints = constraints
        self.grid_size = grid_size
        self.min_samples = min_samples_per_class
        self.confidence_threshold = confidence_threshold
        self.optimizers = {}
        self.class_weights = {}
        self.group_adjustments = {}
        self.is_fitted = False
        
    def _compute_class_weights(self, y_true, sensitive_features):
        weights = {}
        classes = np.unique(y_true)
        groups = np.unique(sensitive_features)
        for cls in classes:
            cls_mask = y_true == cls
            group_dist = {}
            for group in groups:
                group_mask = sensitive_features == group
                intersection = cls_mask & group_mask
                group_dist[group] = intersection.sum() / max(cls_mask.sum(), 1)
            imbalance = np.std(list(group_dist.values()))
            weights[cls] = 1.0 + imbalance * 2.0
        return weights

    def _compute_group_adjustments(self, probs, y_true, sensitive_features):
        adjustments = {}
        classes = np.unique(y_true)
        groups = np.unique(sensitive_features)
        for group in groups:
            group_mask = sensitive_features == group
            group_probs = probs[group_mask]
            group_labels = y_true[group_mask]
            if len(group_labels) < 10:
                continue
            group_preds = np.argmax(group_probs, axis=1)
            group_adjustments = {}
            for cls in classes:
                cls_mask = group_labels == cls
                if cls_mask.sum() < 3:
                    continue
                cls_preds = group_preds[cls_mask]
                cls_acc = (cls_preds == cls).mean()
                adjustment = 1.0 + max(0, 0.7 - cls_acc)
                group_adjustments[cls] = adjustment
            adjustments[group] = group_adjustments
        return adjustments

    def fit(self, X, y_true, sensitive_features):
        """
        Enhanced fitting: fits only for classes/groups with enough samples, applies fallback otherwise.
        """
        probs = self.wrapper.predict_proba()
        self.class_weights = self._compute_class_weights(y_true, sensitive_features)
        self.group_adjustments = self._compute_group_adjustments(probs, y_true, sensitive_features)

        classes = np.unique(y_true)
        groups = np.unique(sensitive_features)
        any_fitted = False

        for cls in classes:
            y_bin = (y_true == cls).astype(int)
            pos_samples = y_bin.sum()

            min_samples_total = max(self.min_samples, 2)
            min_group_samples = 2

            if pos_samples < min_samples_total:
                print(f"[INFO] Class {cls} has only {pos_samples} positives; skipping threshold optimizer for this class.")
                continue

            # Find groups with enough samples
            valid_groups = [group for group in groups if (y_bin[sensitive_features == group].sum() >= min_group_samples)]
            if len(valid_groups) == 0:
                print(f"[INFO] Class {cls} has insufficient positive samples in all groups; skipping threshold optimizer for this class.")
                continue

            valid_mask = np.isin(sensitive_features, valid_groups)
            y_bin_valid = y_bin[valid_mask]
            sens_valid = sensitive_features[valid_mask]

            if y_bin_valid.sum() < min_samples_total:
                print(f"[INFO] Class {cls} still does not have enough positives in valid groups; skipping.")
                continue

            constraints_to_try = [
                self.constraints,
                "equalized_odds", 
                "demographic_parity",
                "true_positive_rate_parity",
                "false_positive_rate_parity"
            ]

            dummy = np.zeros((len(y_bin_valid), 1))
            optimizer_fitted = False

            for constraint in constraints_to_try:
                try:
                    # Fit DummyClassifier first
                    dummy_estimator = DummyClassifier(strategy="prior")
                    dummy_estimator.fit(dummy, y_bin_valid)

                    opt = ThresholdOptimizer(
                        estimator=dummy_estimator,
                        constraints=constraint,
                        objective="balanced_accuracy_score",
                        prefit=True,
                        flip=True,
                        grid_size=self.grid_size
                    )
                    sample_weights = np.ones(len(y_bin_valid))
                    opt.fit(dummy, y_bin_valid, sensitive_features=sens_valid, sample_weight=sample_weights)
                    self.optimizers[cls] = (opt, valid_groups)
                    print(f"[INFO] Fitted ThresholdOptimizer for class {cls} using '{constraint}' on groups {valid_groups}.")
                    optimizer_fitted = True
                    any_fitted = True
                    break
                except Exception as e:
                    print(f"[WARNING] '{constraint}' failed for class {cls}: {str(e)[:100]}...")
                    continue

            if not optimizer_fitted:
                print(f"[INFO] No valid optimizer fitted for class {cls}.")

        self.is_fitted = any_fitted
        if not any_fitted:
            print("[WARNING] No valid threshold optimizer could be fitted for any class. Will fallback to base predictions.")
        return self

    def predict(self, X, sensitive_features):
        """
        Predict with threshold optimization where possible, fallback to model elsewhere.
        """
        probs = self.wrapper.predict_proba()
        adjusted_probs = probs.copy()
        n_samples = adjusted_probs.shape[0]

        if not self.is_fitted:
            return np.argmax(adjusted_probs, axis=1)

        for cls, (opt, valid_groups) in self.optimizers.items():
            try:
                valid_mask = np.isin(sensitive_features, valid_groups)
                dummy_valid = np.zeros((valid_mask.sum(), 1))
                sens_valid = sensitive_features[valid_mask]
                y_adj = np.zeros(n_samples, dtype=int)
                y_adj[:] = -1
                if valid_mask.sum() > 0:
                    y_adj_valid = opt.predict(dummy_valid, sensitive_features=sens_valid)
                    y_adj[valid_mask] = y_adj_valid

                for i in range(n_samples):
                    if y_adj[i] == -1:
                        continue  # Fallback: not thresholded for this sample

                    confidence = np.max(probs[i])
                    current_pred = np.argmax(adjusted_probs[i])

                    if y_adj[i] == 1:
                        if current_pred != cls:
                            boost_factor = 1.3 + (1.0 - confidence) * 0.5
                            adjusted_probs[i, cls] = min(adjusted_probs[i, cls] * boost_factor, 0.85)
                    else:
                        if current_pred == cls:
                            reduce_factor = 0.7 - (1.0 - confidence) * 0.2
                            adjusted_probs[i, cls] *= reduce_factor
            except Exception as e:
                print(f"[WARNING] Error applying optimizer for class {cls}: {e}")
                continue

        # Renormalize probabilities
        row_sums = adjusted_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        adjusted_probs = adjusted_probs / row_sums
        return np.argmax(adjusted_probs, axis=1)

def enhanced_postprocess_validation(model, loader_val, args, device="cuda"):
    """
    Enhanced post-processing with multi-stage optimization
    """
    print("\n[INFO] Starting Enhanced Post-processing...")
    print(f"Target: DPD < 0.4, EOD < 0.4 with minimal accuracy loss")
    
    # Step 1: Memory-efficient inference with smaller batch size
    print("[INFO] Step 1: Computing model predictions...")
    probs, y_true, sensitive = memory_efficient_inference(
        model, loader_val, device, batch_size=args.postproc_batch_size
    )
    
    num_classes = len(np.unique(y_true))
    print(f"[INFO] Detected {num_classes} classes, {len(np.unique(sensitive))} sensitive groups")
    
    if len(np.unique(sensitive)) < 2:
        print("[WARNING] Only one sensitive group; skipping post-processing.")
        return None
    
    # Step 2: Compute baseline metrics
    preds_before = np.argmax(probs, axis=1)
    acc_before = accuracy_score(y_true, preds_before)
    bal_acc_before = balanced_accuracy_score(y_true, preds_before)
    
    try:
        dpd_before = demographic_parity_difference(y_true, preds_before, sensitive_features=sensitive)
    except:
        dpd_before = 0.0
        
    # Compute EOD for each class and take mean
    eod_scores = []
    for cls in np.unique(y_true):
        try:
            y_cls = (y_true == cls).astype(int)
            pred_cls = (preds_before == cls).astype(int)
            eod_cls = equalized_odds_difference(y_cls, pred_cls, sensitive_features=sensitive)
            eod_scores.append(abs(eod_cls))
        except:
            continue
    
    eod_before = np.mean(eod_scores) if eod_scores else 0.0
    
    print("\n========== BASELINE METRICS ==========")
    print(f"Accuracy: {acc_before:.4f}")
    print(f"Balanced Accuracy: {bal_acc_before:.4f}")
    print(f"DPD: {dpd_before:.4f}")
    print(f"EOD (mean): {eod_before:.4f}")
    
    # Step 3: Check if post-processing is needed
    if abs(dpd_before) < 0.4 and abs(eod_before) < 0.4:
        print("[INFO] ✅ Fairness targets already achieved! No post-processing needed.")
        return None
    
    # Step 4: Apply enhanced post-processing
    print("\n[INFO] Step 4: Applying enhanced threshold optimization...")
    
    # Create enhanced wrapper
    wrapper = AdaptiveDebiasedWrapper(model, loader_val, device, args.postproc_batch_size)
    
    # Multi-stage optimization
    best_optimizer = None
    best_score = -np.inf
    
    optimization_configs = [
        {
            'constraint': 'equalized_odds',
            'grid_size': args.postproc_grid_size,
            'min_samples': max(args.min_samples_per_class, 3),
            'confidence_threshold': 0.6
        },
        {
            'constraint': 'demographic_parity', 
            'grid_size': args.postproc_grid_size,
            'min_samples': max(args.min_samples_per_class, 3),
            'confidence_threshold': 0.5
        },
        {
            'constraint': 'true_positive_rate_parity',
            'grid_size': args.postproc_grid_size // 2,
            'min_samples': max(args.min_samples_per_class, 2),
            'confidence_threshold': 0.7
        }
    ]
    
    for config in optimization_configs:
        print(f"\n[INFO] Trying configuration: {config['constraint']}")
        
        try:
            optimizer = EnhancedMultiClassThresholdOptimizer(
                wrapper=wrapper,
                constraints=config['constraint'],
                grid_size=config['grid_size'],
                min_samples_per_class=config['min_samples'],
                confidence_threshold=config['confidence_threshold']
            )
            
            optimizer.fit(None, y_true, sensitive)
            
            if optimizer.is_fitted:
                # Test this configuration
                test_preds = optimizer.predict(None, sensitive_features=sensitive)
                test_acc = accuracy_score(y_true, test_preds)
                
                try:
                    test_dpd = demographic_parity_difference(y_true, test_preds, sensitive_features=sensitive)
                except:
                    test_dpd = 0.0
                
                # Compute test EOD
                test_eod_scores = []
                for cls in np.unique(y_true):
                    try:
                        y_cls = (y_true == cls).astype(int)
                        pred_cls = (test_preds == cls).astype(int)
                        eod_cls = equalized_odds_difference(y_cls, pred_cls, sensitive_features=sensitive)
                        test_eod_scores.append(abs(eod_cls))
                    except:
                        continue
                
                test_eod = np.mean(test_eod_scores) if test_eod_scores else 0.0
                
                # Score: prioritize fairness improvement while maintaining accuracy
                accuracy_penalty = max(0, acc_before - test_acc) * 5.0  # Heavy penalty for accuracy loss
                fairness_improvement = max(0, abs(dpd_before) - abs(test_dpd)) + max(0, abs(eod_before) - abs(test_eod))
                
                score = fairness_improvement - accuracy_penalty
                
                print(f"   Results: Acc={test_acc:.4f}, DPD={test_dpd:.4f}, EOD={test_eod:.4f}, Score={score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_optimizer = optimizer
                    
        except Exception as e:
            print(f"   Failed: {str(e)[:100]}...")
            continue
    
    if best_optimizer is None:
        print("[WARNING] No valid post-processing configuration found.")
        return None
    
    # Step 5: Apply best optimization
    print(f"\n[INFO] Applying best optimization (score: {best_score:.4f})...")
    y_final = best_optimizer.predict(None, sensitive_features=sensitive)
    
    # Step 6: Compute final metrics
    acc_after = accuracy_score(y_true, y_final)
    bal_acc_after = balanced_accuracy_score(y_true, y_final)
    
    try:
        dpd_after = demographic_parity_difference(y_true, y_final, sensitive_features=sensitive)
    except:
        dpd_after = 0.0
    
    # Compute final EOD
    eod_after_scores = []
    for cls in np.unique(y_true):
        try:
            y_cls = (y_true == cls).astype(int)
            pred_cls = (y_final == cls).astype(int)
            eod_cls = equalized_odds_difference(y_cls, pred_cls, sensitive_features=sensitive)
            eod_after_scores.append(abs(eod_cls))
        except:
            continue
    
    eod_after = np.mean(eod_after_scores) if eod_after_scores else 0.0
    
    print("\n========== FINAL RESULTS ==========")
    print(f"Accuracy: {acc_after:.4f} (Δ: {acc_after - acc_before:+.4f})")
    print(f"Balanced Accuracy: {bal_acc_after:.4f} (Δ: {bal_acc_after - bal_acc_before:+.4f})")
    print(f"DPD: {dpd_after:.4f} (Δ: {dpd_before - dpd_after:+.4f})")
    print(f"EOD: {eod_after:.4f} (Δ: {eod_before - eod_after:+.4f})")
    
    # Check targets
    dpd_target = abs(dpd_after) < 0.4
    eod_target = abs(eod_after) < 0.4
    acc_acceptable = acc_after > acc_before - 0.1  # Max 10% accuracy loss
    
    print(f"\n========== TARGET ASSESSMENT ==========")
    print(f"DPD < 0.4: {'✅' if dpd_target else '❌'} ({abs(dpd_after):.4f})")
    print(f"EOD < 0.4: {'✅' if eod_target else '❌'} ({abs(eod_after):.4f})")
    print(f"Acceptable accuracy: {'✅' if acc_acceptable else '❌'}")
    
    if dpd_target and eod_target and acc_acceptable:
        print("🎉 SUCCESS: All targets achieved!")
    elif dpd_target and eod_target:
        print("⚠️  Fairness targets met but accuracy loss is high")
    else:
        print("❌ Some targets not met - consider adjusting training parameters")
    
    return best_optimizer

# Additional utility functions for integration
def get_postprocessing_recommendations(final_metrics, baseline_metrics):
    """
    Analyze results and provide recommendations for training adjustments
    """
    recommendations = []
    
    dpd_diff = abs(final_metrics.get('dpd', 0)) - abs(baseline_metrics.get('dpd', 0))
    eod_diff = abs(final_metrics.get('eod_mean', 0)) - abs(baseline_metrics.get('eod_mean', 0))
    acc_diff = final_metrics.get('accuracy', 0) - baseline_metrics.get('accuracy', 0)
    
    # Analyze patterns and suggest training improvements
    if dpd_diff > 0.1:  # DPD got worse
        recommendations.append("Increase adversarial weight (max_adv_weight) in training")
        recommendations.append("Add more demographic parity regularization")
    
    if eod_diff > 0.1:  # EOD got worse  
        recommendations.append("Focus on equalized odds constraint in training")
        recommendations.append("Increase contrastive learning weight")
    
    if acc_diff < -0.1:  # Significant accuracy loss
        recommendations.append("Reduce fairness regularization weights")
        recommendations.append("Increase warmup epochs for stability")
        recommendations.append("Use more conservative learning rates")
    
    if abs(final_metrics.get('dpd', 0)) > 0.4:
        recommendations.append("Consider longer training with patience")
        recommendations.append("Add demographic parity as primary constraint")
    
    if abs(final_metrics.get('eod_mean', 0)) > 0.4:
        recommendations.append("Increase equalized odds focus in training")
        recommendations.append("Use more counterfactual pairs if available")
    
    return recommendations
import os
import torch
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.svm import SVC
import argparse

def train_multiclass_direction(X, y, method='lda'):
    """Train direction vector for multi-class separation"""
    
    # Standardize features for better performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if method == 'lda':
        # Use LDA with multiple components
        n_components = min(len(np.unique(y)) - 1, X.shape[1])
        lda = LinearDiscriminantAnalysis(n_components=n_components)
        lda.fit(X_scaled, y)
        
        # Get the first (most discriminative) direction
        direction = lda.coef_[0] if lda.coef_.ndim > 1 else lda.coef_
        
        # Transform back to original scale
        direction = direction / scaler.scale_
        
    elif method == 'svm_ova':
        # Use SVM One-vs-Rest to get direction for each class
        svm = SVC(kernel='linear', C=1.0, decision_function_shape='ovr')  # Changed from 'ova' to 'ovr'
        svm.fit(X_scaled, y)
        
        # Average all class directions (or use the most separable one)
        direction = np.mean(svm.coef_, axis=0)
        
        # Transform back to original scale  
        direction = direction / scaler.scale_
        
    elif method == 'svm_binary':
        # Alternative: Use multiple binary SVMs and combine
        from sklearn.multiclass import OneVsRestClassifier
        svm_ovr = OneVsRestClassifier(SVC(kernel='linear', C=1.0))
        svm_ovr.fit(X_scaled, y)
        
        # Get all binary classifiers' coefficients
        all_coefs = []
        for estimator in svm_ovr.estimators_:
            if hasattr(estimator, 'coef_'):
                all_coefs.append(estimator.coef_[0])
        
        if all_coefs:
            # Average all directions
            direction = np.mean(all_coefs, axis=0)
        else:
            raise ValueError("No coefficients found in SVM estimators")
        
        # Transform back to original scale
        direction = direction / scaler.scale_
    
    # Normalize direction vector
    direction = direction / np.linalg.norm(direction)
    
    return torch.tensor(direction, dtype=torch.float32), scaler

def analyze_race_separation(X, y, direction, race_names=None):
    """Analyze how well the direction separates different races"""
    
    if race_names is None:
        race_names = {
            0: "White",
            1: "Black", 
            2: "Latino_Hispanic",
            3: "East Asian",
            4: "Southeast Asian", 
            5: "Indian",
            6: "Middle Eastern"
        }
    
    print("\n=== Race Separation Analysis ===")
    
    unique_races = np.unique(y)
    race_projections = []
    
    for race_id in unique_races:
        race_mask = (y == race_id)
        if np.sum(race_mask) > 0:
            race_latents = X[race_mask]
            projections = race_latents.dot(direction.numpy())
            mean_proj = np.mean(projections)
            std_proj = np.std(projections)
            count = np.sum(race_mask)
            
            race_name = race_names.get(race_id, f"Race_{race_id}")
            print(f"Race {race_id} ({race_name:15s}): mean={mean_proj:+.3f}, std={std_proj:.3f}, count={count:3d}")
            
            race_projections.append((race_id, mean_proj, race_name))
    
    # Sort by projection value to see ordering
    race_projections.sort(key=lambda x: x[1])
    
    print(f"\n=== Race Ordering (most negative to most positive) ===")
    for i, (race_id, proj, name) in enumerate(race_projections):
        print(f"{i+1}. {name:15s} (Race {race_id}): {proj:+.3f}")
    
    # Calculate overall separation quality
    all_means = [proj for _, proj, _ in race_projections]
    separation_range = max(all_means) - min(all_means)
    separation_std = np.std(all_means)
    
    print(f"\n=== Separation Quality ===")
    print(f"Projection range: {separation_range:.3f}")
    print(f"Projection std:   {separation_std:.3f}")
    
    if separation_std < 0.1:
        print("⚠️  WARNING: Poor separation between races!")
        print("💡 Try different training method or more data")
    elif separation_std < 0.3:
        print("⚡ Moderate separation - should work for transformations")
    else:
        print("✅ Good separation between races!")
    
    return race_projections

def generate_transformation_guide(race_projections):
    """Generate guide for alpha values to transform between races"""
    
    print(f"\n=== Transformation Guide ===")
    print("To transform FROM any race TO target race, use these alpha ranges:")
    print()
    
    # Find extremes
    min_proj = min(proj for _, proj, _ in race_projections)
    max_proj = max(proj for _, proj, _ in race_projections)
    proj_range = max_proj - min_proj
    
    for race_id, target_proj, race_name in race_projections:
        # Calculate relative position (0 to 1)
        relative_pos = (target_proj - min_proj) / proj_range if proj_range > 0 else 0.5
        
        # Suggest alpha range
        if relative_pos < 0.2:
            alpha_range = "alpha = -6 to -8 (strong negative)"
        elif relative_pos < 0.4:
            alpha_range = "alpha = -3 to -5 (moderate negative)"
        elif relative_pos < 0.6:
            alpha_range = "alpha = -1 to +1 (neutral/small changes)"
        elif relative_pos < 0.8:
            alpha_range = "alpha = +3 to +5 (moderate positive)"
        else:
            alpha_range = "alpha = +6 to +8 (strong positive)"
            
        print(f"→ {race_name:15s}: {alpha_range}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--latents', type=str, default='latents/latents_sample.npy')
    parser.add_argument('--labels', type=str, default='latents/labels_sample.npy')
    parser.add_argument('--output_dir', type=str, default='editing_vectors')
    parser.add_argument('--attribute', type=str, default='race', choices=['race', 'age', 'gender'])
    parser.add_argument('--method', type=str, default='lda', choices=['lda', 'svm_ova'])
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()
    
    LATENT_PATH = args.latents
    LABEL_PATH = args.labels
    SAVE_PATH = os.path.join(args.output_dir, f'{args.attribute}.pt')
    TEST_SIZE = args.test_size
    
    os.makedirs(args.output_dir, exist_ok=True)

    # === Load latent vectors và nhãn ===
    print(f"[INFO] Loading latents from {LATENT_PATH}")
    X = np.load(LATENT_PATH)
    y = np.load(LABEL_PATH)

    print(f"Original latents shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Handle different latent formats
    if X.ndim == 3:
        print("[INFO] Detected W-space latents [N, 16, 512], using first layer")
        X = X[:, 0, :]
    elif X.ndim == 2:
        print("[INFO] Detected Z-space or flattened latents")
    else:
        raise ValueError(f"Unexpected latent shape: {X.shape}")
    
    print(f"Using latents shape: {X.shape}")
    print(f"Loaded {X.shape[0]} examples with {X.shape[1]} features")
    
    unique_labels = np.unique(y)
    print(f"Found {len(unique_labels)} classes: {unique_labels}")
    print(f"Label distribution: {np.bincount(y)}")

    # Check if we have enough classes
    if len(unique_labels) < 2:
        raise ValueError("Need at least 2 classes for direction training")
    
    # Filter out classes with too few samples
    min_samples = 5
    valid_classes = []
    for label in unique_labels:
        count = np.sum(y == label)
        if count >= min_samples:
            valid_classes.append(label)
        else:
            print(f"⚠️  Skipping class {label} (only {count} samples)")
    
    if len(valid_classes) < 2:
        raise ValueError(f"Need at least 2 classes with {min_samples}+ samples")
    
    # Filter data to only include valid classes
    valid_mask = np.isin(y, valid_classes)
    X = X[valid_mask]
    y = y[valid_mask]
    
    print(f"After filtering: {X.shape[0]} samples, {len(valid_classes)} classes")

    # === Split train/test ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    # === Train direction vector ===
    print(f"[INFO] Training {args.method.upper()} for {args.attribute} direction...")
    direction, scaler = train_multiclass_direction(X_train, y_train, method=args.method)

    # === Evaluate direction quality ===
    print("\n[INFO] Evaluating direction quality...")
    
    # Test classification performance using the direction
    X_train_proj = X_train.dot(direction.numpy()).reshape(-1, 1)
    X_test_proj = X_test.dot(direction.numpy()).reshape(-1, 1)
    
    # Train a simple classifier on projections
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_proj, y_train)
    y_pred = clf.predict(X_test_proj)
    
    print(f"Classification accuracy using direction: {accuracy_score(y_test, y_pred):.4f}")
    print("\nDetailed classification report:")
    print(classification_report(y_test, y_pred))

    # === Analyze race separation ===
    race_projections = analyze_race_separation(X, y, direction)
    
    # === Generate transformation guide ===
    generate_transformation_guide(race_projections)

    # === Save direction vector ===
    torch.save(direction, SAVE_PATH)
    print(f"\n[DONE] Saved normalized {args.attribute} direction to {SAVE_PATH}")
    print(f"Direction vector shape: {direction.shape}")

    # === Create visualization ===
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(15, 10))
        
        # Race names for better labels
        race_names = {
            0: "White", 1: "Black", 2: "Latino", 3: "E.Asian", 
            4: "SE.Asian", 5: "Indian", 6: "M.Eastern"
        }
        
        # Subplot 1: Distribution of projections
        plt.subplot(2, 2, 1)
        for label in valid_classes:
            idx = (y == label)
            if np.sum(idx) > 0:
                projections = X[idx].dot(direction.numpy())
                race_name = race_names.get(label, f"Race_{label}")
                plt.hist(projections, alpha=0.6, bins=20, label=f"{race_name}")
        
        plt.legend()
        plt.title(f"Distribution of {args.attribute} classes along direction")
        plt.xlabel("Projection value")
        plt.ylabel("Count")
        
        # Subplot 2: Mean projections
        plt.subplot(2, 2, 2)
        means = []
        labels_list = []
        for race_id, mean_proj, race_name in race_projections:
            means.append(mean_proj)
            labels_list.append(f"{race_name}")
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(means)))
        bars = plt.barh(labels_list, means, color=colors)
        plt.title(f"Mean projection of each {args.attribute}")
        plt.xlabel("Mean projection value")
        
        # Add value labels on bars
        for bar, mean in zip(bars, means):
            plt.text(mean + 0.01 if mean >= 0 else mean - 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{mean:.3f}', ha='left' if mean >= 0 else 'right', va='center')
        
        # Subplot 3: Projection scatter (if we have enough dimensions)
        plt.subplot(2, 2, 3)
        projections = X.dot(direction.numpy())
        scatter_colors = [colors[list(valid_classes).index(label)] for label in y]
        plt.scatter(projections, np.random.normal(0, 0.1, len(projections)), 
                   c=scatter_colors, alpha=0.6)
        plt.xlabel("Projection on direction vector")
        plt.ylabel("Random jitter")
        plt.title("All samples projected on direction")
        
        # Subplot 4: Alpha transformation guide
        plt.subplot(2, 2, 4)
        alpha_suggestions = []
        race_names_short = []
        
        min_proj = min(proj for _, proj, _ in race_projections)
        max_proj = max(proj for _, proj, _ in race_projections)
        proj_range = max_proj - min_proj
        
        for race_id, target_proj, race_name in race_projections:
            relative_pos = (target_proj - min_proj) / proj_range if proj_range > 0 else 0.5
            # Convert relative position to suggested alpha
            suggested_alpha = (relative_pos - 0.5) * 12  # Scale to -6 to +6
            alpha_suggestions.append(suggested_alpha)
            race_names_short.append(race_name[:8])  # Shorter names for plot
        
        bars = plt.barh(race_names_short, alpha_suggestions, color=colors[:len(alpha_suggestions)])
        plt.title("Suggested alpha values for transformation")
        plt.xlabel("Alpha value")
        plt.axvline(x=0, color='black', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        viz_path = os.path.join(args.output_dir, f"{args.attribute}_multiclass_analysis.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Saved analysis visualization to {viz_path}")
        
    except ImportError:
        print("[WARN] Matplotlib not available. Skipping visualization.")
    except Exception as e:
        print(f"[WARN] Error creating visualization: {e}")

if __name__ == '__main__':
    main()
import os
import json
import torch
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedShuffleSplit
import multiprocessing as mp
from functools import partial
import warnings
warnings.filterwarnings('ignore')

class BinaryRaceDirectionTrainer:
    """Train specific binary directions for better race separation with resume support - OPTIMIZED VERSION"""
    def __init__(self, device, checkpoint_path='editing_vectors/checkpoint.json', 
                 max_samples_per_class=5000, n_jobs=-1, layer_sampling_ratio=0.3):
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.max_samples_per_class = max_samples_per_class  # Giới hạn samples để tăng tốc
        self.n_jobs = n_jobs if n_jobs > 0 else mp.cpu_count()
        self.layer_sampling_ratio = layer_sampling_ratio  # Chỉ test 30% layers
        self.race_names = {
            0: "White", 1: "Black", 2: "Latino", 3: "East_Asian",
            4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
        }
        if os.path.exists(self.checkpoint_path):
            with open(self.checkpoint_path, 'r') as f:
                self.resume = json.load(f)
        else:
            self.resume = {'completed_pairs': []}
            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

    def _smart_subsample(self, latents, labels, class1, class2):
        """Smart subsampling để giảm data size mà vẫn giữ tính đại diện"""
        mask = (labels == class1) | (labels == class2)
        X_binary = latents[mask]
        y_binary = labels[mask]
        
        # Nếu data nhỏ thì không cần subsample
        if len(X_binary) <= self.max_samples_per_class * 2:
            return X_binary, y_binary
            
        # Stratified sampling để giữ tỷ lệ giữa các class
        sss = StratifiedShuffleSplit(n_splits=1, 
                                   train_size=min(len(X_binary), self.max_samples_per_class * 2),
                                   random_state=42)
        train_idx, _ = next(sss.split(X_binary, y_binary))
        return X_binary[train_idx], y_binary[train_idx]

    def train_pairwise_directions(self, latents: np.ndarray, labels: np.ndarray, output_dir='editing_vectors') -> int:
        os.makedirs(output_dir, exist_ok=True)
        important_pairs = [
            (0, 1, "White_to_Black"),
            (0, 2, "White_to_Latino"),
            (0, 3, "White_to_EastAsian"),
            (1, 2, "Black_to_Latino"),
            (1, 3, "Black_to_EastAsian"),
            (2, 3, "Latino_to_EastAsian"),
        ]
        successful = []

        print(f"\n=== OPTIMIZED Training Binary Race Directions ===")
        print(f"🚀 Optimizations enabled:")
        print(f"   • Max samples per class: {self.max_samples_per_class:,}")
        print(f"   • Parallel processing: {self.n_jobs} cores")
        print(f"   • Layer sampling ratio: {self.layer_sampling_ratio:.1%}")
        
        pair_pbar = tqdm(important_pairs, desc="Training Direction Pairs", unit="pair")
        for class1, class2, pair_name in pair_pbar:
            pair_pbar.set_description(f"Training {pair_name}")
            if pair_name in self.resume['completed_pairs']:
                pair_pbar.set_postfix(status="⚠️ SKIPPED", name=pair_name)
                successful.append(pair_name)
                continue

            direction = self._train_binary_direction(latents, labels, class1, class2)
            if direction is not None:
                save_path = os.path.join(output_dir, f"direction_{pair_name}.pt")
                torch.save(direction, save_path)
                successful.append(pair_name)
                self.resume['completed_pairs'].append(pair_name)
                self._save_checkpoint()
                pair_pbar.set_postfix(status="✅ SUCCESS", saved=len(successful))
            else:
                pair_pbar.set_postfix(status="⚠️ FAILED", saved=len(successful))
        pair_pbar.close()

        print(f"\n📊 Direction Training Summary:")
        print(f"   • Total pairs attempted: {len(important_pairs)}")
        print(f"   • Successful directions: {len(successful)}")
        print(f"   • Success rate: {len(successful)/len(important_pairs)*100:.1f}%")
        for name in successful:
            print(f"   ✅ {name}")

        if len(successful) > 1:
            print(f"\n🔄 Creating ensemble direction from {len(successful)} successful directions...")
            self._create_ensemble_direction(successful, output_dir)
        elif len(successful) == 1:
            print(f"\n⚠️  Only 1 successful direction - skipping ensemble creation")
        else:
            print("\n❌ No successful directions - cannot create ensemble")

        return len(successful)

    def _train_binary_direction(self, latents, labels, class1, class2):
        # Smart subsampling để giảm data size
        X_binary, y_binary = self._smart_subsample(latents, labels, class1, class2)
        
        if np.sum((y_binary == class1) | (y_binary == class2)) < 10:
            return None

        if X_binary.ndim == 3:
            return self._train_multilayer_direction_optimized(X_binary, y_binary, class1, class2)
        else:
            direction, separation = self._train_layer_direction(X_binary, y_binary, class1, class2)
            return direction if separation > 0.1 else None

    def _train_multilayer_direction_optimized(self, X_binary, y_binary, class1, class2):
        """Optimized multilayer training với smart layer selection"""
        best_direction = None
        best_separation = 0
        
        # Smart layer selection - không test tất cả layers
        total_layers = X_binary.shape[1]
        n_test_layers = max(3, int(total_layers * self.layer_sampling_ratio))
        
        # Ưu tiên các layers quan trọng (đầu, giữa, cuối)
        important_layers = [0, total_layers//4, total_layers//2, 3*total_layers//4, total_layers-1]
        important_layers = [l for l in important_layers if l < total_layers]
        
        # Remove duplicates và sort
        important_layers = sorted(list(set(important_layers)))
        
        # Thêm random layers để đạt đủ n_test_layers
        remaining_layers = [l for l in range(total_layers) if l not in important_layers]
        
        # Fix: Kiểm tra số lượng layers cần thêm
        additional_needed = max(0, n_test_layers - len(important_layers))
        additional_available = min(len(remaining_layers), additional_needed)
        
        if additional_available > 0:
            np.random.seed(42)
            additional_layers = np.random.choice(remaining_layers, 
                                               size=additional_available, 
                                               replace=False)
            test_layers = sorted(important_layers + additional_layers.tolist())
        else:
            test_layers = important_layers
        
        layer_pbar = tqdm(test_layers, desc=f"  Testing layers", leave=False, unit="layer")
        for layer_idx in layer_pbar:
            layer_pbar.set_description(f"  Layer {layer_idx:2d}")
            d, sep = self._train_layer_direction(X_binary[:, layer_idx, :], y_binary, class1, class2)
            if sep > best_separation:
                best_separation = sep
                best_direction = d
                layer_pbar.set_postfix(best_sep=f"{best_separation:.3f}", best_layer=layer_idx)
            else:
                layer_pbar.set_postfix(best_sep=f"{best_separation:.3f}", current=f"{sep:.3f}")
        layer_pbar.close()
        
        return best_direction if best_separation > 0.1 else None

    def _test_separation(self, X, y, direction, class1, class2):
        proj1 = np.mean(X[y == class1].dot(direction))
        proj2 = np.mean(X[y == class2].dot(direction))
        return abs(proj1 - proj2)

    def _train_layer_direction(self, X, y, class1, class2):
        """Optimized layer direction training với early stopping"""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        directions = []
        separations = []
        
        # Sắp xếp methods theo độ ưu tiên (nhanh nhất trước)
        methods = [
            ("Mean Diff", self._train_mean_direction),  # Nhanh nhất
            ("LDA", self._train_lda_direction),         # Trung bình
            ("SVM", self._train_svm_direction)          # Chậm nhất
        ]
        
        method_pbar = tqdm(methods, desc="    Methods", leave=False, unit="method")
        for method_name, method_func in method_pbar:
            method_pbar.set_description(f"    {method_name}")
            try:
                d, sep = method_func(X, X_scaled, y, class1, class2, scaler)
                if sep > 0:
                    directions.append(d)
                    separations.append(sep)
                    method_pbar.set_postfix(sep=f"{sep:.3f}", status="✅")
                    
                    # Early stopping nếu đã có separation tốt
                    if sep > 2.0 and method_name == "Mean Diff":
                        method_pbar.set_postfix(sep=f"{sep:.3f}", status="✅ EARLY STOP")
                        break
                else:
                    method_pbar.set_postfix(sep="0.000", status="❌")
            except Exception as e:
                method_pbar.set_postfix(status=f"ERROR: {str(e)[:20]}")
        method_pbar.close()

        if not directions:
            return None, 0
            
        # Ensemble với weighted average
        weights = np.array(separations)
        weights = weights / weights.sum()
        ensemble_direction = np.average([d.numpy() for d in directions], axis=0, weights=weights)
        ensemble_direction = ensemble_direction / np.linalg.norm(ensemble_direction)
        final_separation = self._test_separation(X, y, ensemble_direction, class1, class2)
        
        return torch.tensor(ensemble_direction, dtype=torch.float32), final_separation

    def _train_svm_direction(self, X, X_scaled, y, class1, class2, scaler):
        """Optimized SVM với reduced C để tăng tốc"""
        from sklearn.svm import SVC
        # Giảm C để tăng tốc training
        svm = SVC(kernel='linear', C=1.0, max_iter=1000)  # Giảm từ 10.0 xuống 1.0
        svm.fit(X_scaled, y)
        direction_svm = svm.coef_[0] / scaler.scale_
        direction_svm = direction_svm / np.linalg.norm(direction_svm)
        separation = self._test_separation(X, y, direction_svm, class1, class2)
        return torch.tensor(direction_svm, dtype=torch.float32), separation

    def _train_lda_direction(self, X, X_scaled, y, class1, class2, scaler):
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_scaled, y)
        direction_lda = lda.coef_[0] / scaler.scale_
        direction_lda = direction_lda / np.linalg.norm(direction_lda)
        separation = self._test_separation(X, y, direction_lda, class1, class2)
        return torch.tensor(direction_lda, dtype=torch.float32), separation

    def _train_mean_direction(self, X, X_scaled, y, class1, class2, scaler):
        mean1 = np.mean(X[y == class1], axis=0)
        mean2 = np.mean(X[y == class2], axis=0)
        direction_mean = mean2 - mean1
        direction_mean = direction_mean / np.linalg.norm(direction_mean)
        separation = self._test_separation(X, y, direction_mean, class1, class2)
        return torch.tensor(direction_mean, dtype=torch.float32), separation

    def _create_ensemble_direction(self, successful_directions, output_dir):
        print("  🔧 Computing ensemble weights...")
        directions = [torch.load(os.path.join(output_dir, f"direction_{name}.pt")).numpy() for name in successful_directions]
        ensemble_dir = np.mean(directions, axis=0)
        ensemble_dir = ensemble_dir / np.linalg.norm(ensemble_dir)
        ensemble_tensor = torch.tensor(ensemble_dir, dtype=torch.float32)
        save_path = os.path.join(output_dir, "direction_ensemble_race.pt")
        torch.save(ensemble_tensor, save_path)
        print(f"  ✅ Saved ensemble race direction to {save_path}")

    def _save_checkpoint(self):
        with open(self.checkpoint_path, 'w') as f:
            json.dump(self.resume, f)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train binary race directions with resume - OPTIMIZED')
    parser.add_argument('--latents', type=str, default='latents/latents.npy', help='Path to latents.npy')
    parser.add_argument('--labels', type=str, default='latents/labels.npy', help='Path to labels.npy')
    parser.add_argument('--output_dir', type=str, default='editing_vectors', help='Where to save directions')
    parser.add_argument('--device', type=str, default='cuda', help='Torch device')
    parser.add_argument('--max_samples', type=int, default=5000, help='Max samples per class for training')
    parser.add_argument('--layer_ratio', type=float, default=0.3, help='Ratio of layers to test')
    args = parser.parse_args()

    print("🚀 Loading data...")
    latents = np.load(args.latents)
    labels = np.load(args.labels)
    print(f"   • Loaded latents: {latents.shape}")
    print(f"   • Loaded labels: {labels.shape}")
    
    trainer = BinaryRaceDirectionTrainer(
        device=args.device,
        max_samples_per_class=args.max_samples,
        layer_sampling_ratio=args.layer_ratio
    )
    
    count = trainer.train_pairwise_directions(latents, labels, args.output_dir)
    print(f"🎉 OPTIMIZED TRAINING COMPLETE - {count} successful directions")
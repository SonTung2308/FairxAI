import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import json
from torchvision import transforms
import time
from argparse import ArgumentParser
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import signal

# Setup paths
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
stylegan3_path = os.path.join(project_root, 'stylegan3')
sys.path.append(stylegan3_path)

try:
    import dnnlib
    from stylegan3.legacy import load_network_pkl
except ImportError as e:
    print(f"Error importing StyleGAN3 modules: {e}")
    print("Current sys.path:", sys.path)
    sys.exit(1)

def load_stylegan_generator(pkl_path, device):
    """Load StyleGAN3 generator from pickle file"""
    print(f"Loading StyleGAN3 generator from {pkl_path}")
    with open(pkl_path, 'rb') as f:
        G = load_network_pkl(f)['G_ema'].to(device)
    G.eval()
    return G

class ImprovedStyleGAN3Projector:
    """
    Improved projector with better initialization and multi-stage optimization
    """
    def __init__(self, G, device, w_avg_samples=10000):
        self.G = G
        self.device = device
        
        # Precompute W average
        z_samples = torch.randn(w_avg_samples, self.G.z_dim, device=device)
        with torch.no_grad():
            self.w_avg = self.G.mapping(z_samples, None).mean(0, keepdim=True)
        
        # Setup feature extractor for perceptual loss
        self.setup_perceptual_loss()
    
    def setup_perceptual_loss(self):
        """Setup VGG-based perceptual loss"""
        try:
            import torchvision.models as models
            self.vgg = models.vgg16(pretrained=True).features[:16].to(self.device).eval()
            for param in self.vgg.parameters():
                param.requires_grad = False
        except:
            print("VGG not available, using MSE loss only")
            self.vgg = None
    
    def perceptual_loss(self, img1, img2):
        """Compute perceptual loss using VGG features"""
        if self.vgg is None:
            return torch.nn.functional.mse_loss(img1, img2)
        
        # Resize to VGG input size
        img1_small = torch.nn.functional.interpolate(img1, size=(224, 224), mode='bilinear')
        img2_small = torch.nn.functional.interpolate(img2, size=(224, 224), mode='bilinear')
        
        # Normalize for VGG
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        img1_norm = (img1_small * 0.5 + 0.5 - mean) / std
        img2_norm = (img2_small * 0.5 + 0.5 - mean) / std
        
        # Extract features
        feat1 = self.vgg(img1_norm)
        feat2 = self.vgg(img2_norm)
        
        return torch.nn.functional.mse_loss(feat1, feat2)
    
    def project_multistage(self, target_image, verbose=False, iters_stage1=500, iters_stage2=500):
        """Multi-stage projection with different learning rates"""
        target_image = target_image.to(self.device).to(torch.float32)
        w = self.w_avg.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=0.1)
        for i in range(iters_stage1):
            synth_image = self.G.synthesis(w)
            loss = torch.nn.functional.mse_loss(synth_image, target_image)
            reg_loss = 0.01 * ((w - self.w_avg) ** 2).sum()
            total_loss = loss + reg_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        optimizer = torch.optim.Adam([w], lr=0.01)
        pbar = range(iters_stage2)
        if verbose:
            pbar = tqdm(pbar, desc='Fine-tuning projection')
        for i in pbar:
            synth_image = self.G.synthesis(w)
            mse_loss = torch.nn.functional.mse_loss(synth_image, target_image)
            perc_loss = self.perceptual_loss(synth_image, target_image)
            reg_loss = 0.01 * ((w - self.w_avg) ** 2).sum()
            total_loss = mse_loss + 0.1 * perc_loss + reg_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            if verbose and i % 100 == 0:
                pbar.set_postfix(
                    mse=f"{mse_loss.item():.4f}",
                    perc=f"{perc_loss.item():.4f}"
                )
        return w.detach()

class BinaryRaceDirectionTrainer:
    """Train specific binary directions for better race separation"""
    def __init__(self, device):
        self.device = device
        self.race_names = {
            0: "White", 1: "Black", 2: "Latino", 3: "East_Asian",
            4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
        }
    
    def train_pairwise_directions(self, latents, labels, output_dir):
        """Train binary directions for important race pairs"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Important race pairs for transformation
        important_pairs = [
            (0, 1, "White_to_Black"),
            (0, 2, "White_to_Latino"), 
            (0, 3, "White_to_EastAsian"),
            (1, 2, "Black_to_Latino"),
            (1, 3, "Black_to_EastAsian"),
            (2, 3, "Latino_to_EastAsian"),
        ]
        
        successful_directions = []
        
        print("\n=== Training Binary Race Directions ===")
        
        # Main progress bar for all pairs
        pair_pbar = tqdm(important_pairs, desc="Training Direction Pairs", unit="pair")
        
        for class1, class2, pair_name in pair_pbar:
            pair_pbar.set_description(f"Training {pair_name}")
            
            direction = self._train_binary_direction(latents, labels, class1, class2, pair_name)
            if direction is not None:
                save_path = os.path.join(output_dir, f"direction_{pair_name}.pt")
                torch.save(direction, save_path)
                successful_directions.append((pair_name, direction))
                pair_pbar.set_postfix(status="✅ SUCCESS", saved=len(successful_directions))
            else:
                pair_pbar.set_postfix(status="⚠️ FAILED", saved=len(successful_directions))
        
        pair_pbar.close()
        
        # Summary
        print(f"\n📊 Direction Training Summary:")
        print(f"   • Total pairs attempted: {len(important_pairs)}")
        print(f"   • Successful directions: {len(successful_directions)}")
        print(f"   • Success rate: {len(successful_directions)/len(important_pairs)*100:.1f}%")
        
        for pair_name, _ in successful_directions:
            print(f"   ✅ {pair_name}")
        
        # Create ensemble direction if we have multiple successful directions
        if len(successful_directions) > 1:
            print(f"\n🔄 Creating ensemble direction from {len(successful_directions)} successful directions...")
            self._create_ensemble_direction(successful_directions, output_dir)
        elif len(successful_directions) == 1:
            print(f"\n⚠️  Only 1 successful direction - skipping ensemble creation")
        else:
            print(f"\n❌ No successful directions - cannot create ensemble")
        
        return len(successful_directions)
    
    def _train_binary_direction(self, latents, labels, class1, class2, pair_name):
        """Train direction for specific race pair using multiple methods"""
        
        # Filter to binary problem
        mask = (labels == class1) | (labels == class2)
        if np.sum(mask) < 10:  # Need minimum samples
            return None
            
        X_binary = latents[mask]
        y_binary = labels[mask]
        
        # Try multiple layers if W-space
        if X_binary.ndim == 3:
            best_direction = None
            best_separation = 0
            
            # Test different layers with progress bar
            test_layers = [0, 4, 8, 12, 15]
            available_layers = [l for l in test_layers if l < X_binary.shape[1]]
            
            layer_pbar = tqdm(available_layers, desc=f"  Testing layers", leave=False, unit="layer")
            
            for layer_idx in layer_pbar:
                layer_pbar.set_description(f"  Layer {layer_idx:2d}")
                
                X_layer = X_binary[:, layer_idx, :]
                direction, separation = self._train_layer_direction(X_layer, y_binary, class1, class2)
                
                if separation > best_separation:
                    best_separation = separation
                    best_direction = direction
                    layer_pbar.set_postfix(best_sep=f"{best_separation:.3f}", best_layer=layer_idx)
                else:
                    layer_pbar.set_postfix(best_sep=f"{best_separation:.3f}", current=f"{separation:.3f}")
            
            layer_pbar.close()
            return best_direction if best_separation > 0.1 else None
        else:
            direction, separation = self._train_layer_direction(X_binary, y_binary, class1, class2)
            return direction if separation > 0.1 else None
    
    def _train_layer_direction(self, X, y, class1, class2):
        """Train direction for specific layer using ensemble of methods"""
        from sklearn.svm import SVC
        from sklearn.ensemble import RandomForestClassifier
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        directions = []
        separations = []
        
        # Define methods to try
        methods = [
            ("SVM", self._train_svm_direction),
            ("LDA", self._train_lda_direction), 
            ("Mean Diff", self._train_mean_direction)
        ]
        
        # Train each method with mini progress bar
        method_pbar = tqdm(methods, desc="    Methods", leave=False, unit="method")
        
        for method_name, method_func in method_pbar:
            method_pbar.set_description(f"    {method_name}")
            
            try:
                direction, separation = method_func(X, X_scaled, y, class1, class2, scaler)
                if separation > 0:
                    directions.append(direction)
                    separations.append(separation)
                    method_pbar.set_postfix(sep=f"{separation:.3f}", status="✅")
                else:
                    method_pbar.set_postfix(sep="0.000", status="❌")
            except Exception as e:
                method_pbar.set_postfix(status=f"ERROR: {str(e)[:20]}")
        
        method_pbar.close()
        
        if not directions:
            return None, 0
        
        # Weighted ensemble based on separation quality
        weights = np.array(separations)
        weights = weights / weights.sum()
        
        ensemble_direction = np.average(directions, axis=0, weights=weights)
        ensemble_direction = ensemble_direction / np.linalg.norm(ensemble_direction)
        
        final_separation = self._test_separation(X, y, ensemble_direction, class1, class2)
        
        return torch.tensor(ensemble_direction, dtype=torch.float32), final_separation
    
    def _train_svm_direction(self, X, X_scaled, y, class1, class2, scaler):
        """Train SVM direction"""
        from sklearn.svm import SVC
        svm = SVC(kernel='linear', C=10.0)
        svm.fit(X_scaled, y)
        direction_svm = svm.coef_[0] / scaler.scale_
        direction_svm = direction_svm / np.linalg.norm(direction_svm)
        separation = self._test_separation(X, y, direction_svm, class1, class2)
        return direction_svm, separation
    
    def _train_lda_direction(self, X, X_scaled, y, class1, class2, scaler):
        """Train LDA direction"""
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_scaled, y)
        direction_lda = lda.coef_[0] / scaler.scale_
        direction_lda = direction_lda / np.linalg.norm(direction_lda)
        separation = self._test_separation(X, y, direction_lda, class1, class2)
        return direction_lda, separation
    
    def _train_mean_direction(self, X, X_scaled, y, class1, class2, scaler):
        """Train mean difference direction"""
        mean1 = np.mean(X[y == class1], axis=0)
        mean2 = np.mean(X[y == class2], axis=0)
        direction_mean = mean2 - mean1
        direction_mean = direction_mean / np.linalg.norm(direction_mean)
        separation = self._test_separation(X, y, direction_mean, class1, class2)
        return direction_mean, separation
    
    def _test_separation(self, X, y, direction, class1, class2):
        """Test how well direction separates two classes"""
        proj1 = np.mean(X[y == class1].dot(direction))
        proj2 = np.mean(X[y == class2].dot(direction))
        return abs(proj1 - proj2)
    
    def _create_ensemble_direction(self, successful_directions, output_dir):
        """Create ensemble direction from multiple binary directions"""
        print("  🔧 Computing ensemble weights...")
        
        directions = [dir.numpy() for _, dir in successful_directions]
        
        # Simple average ensemble
        ensemble_dir = np.mean(directions, axis=0)
        ensemble_dir = ensemble_dir / np.linalg.norm(ensemble_dir)
        
        ensemble_tensor = torch.tensor(ensemble_dir, dtype=torch.float32)
        save_path = os.path.join(output_dir, "direction_ensemble_race.pt")
        torch.save(ensemble_tensor, save_path)
        print(f"  ✅ Saved ensemble race direction to {save_path}")

def resume_encode_images(
    df,
    projector,
    device,
    img_dir='data/images/train',
    out_latents='latents/latents.npy',
    out_labels='latents/labels.npy',
    out_mapping='latents/latent_mapping.csv',
    checkpoint_dir='latents',
    checkpoint_step=100,
):
    """Resume-enabled encoding with proper checkpoint handling"""
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    latents_ckpt = os.path.join(checkpoint_dir, 'latents_checkpoint.npy')
    labels_ckpt = os.path.join(checkpoint_dir, 'labels_checkpoint.npy')
    mapping_ckpt = os.path.join(checkpoint_dir, 'latent_mapping_checkpoint.csv')
    
    latents, labels, mapping_records = [], [], []
    start_idx = 0

    # Resume logic - load existing checkpoints
    if os.path.exists(latents_ckpt) and os.path.exists(labels_ckpt) and os.path.exists(mapping_ckpt):
        try:
            latents_data = np.load(latents_ckpt, allow_pickle=True)
            labels_data = np.load(labels_ckpt, allow_pickle=True)
            mapping_df = pd.read_csv(mapping_ckpt)
            
            # Normalize latent shapes
            latents = []
            for arr in latents_data:
                arr = np.array(arr)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                latents.append(arr)
            labels = labels_data.tolist() if labels_data.size > 0 else []
            mapping_records = mapping_df.to_dict('records') if not mapping_df.empty else []
            start_idx = len(latents)
            print(f"[INFO] Resuming from checkpoint at index {start_idx}")
            print(f"[INFO] Loaded {len(latents)} existing latents, {len(labels)} labels")
        except Exception as e:
            print(f"[WARN] Error loading checkpoint: {e}. Starting fresh.")
            latents, labels, mapping_records = [], [], []
            start_idx = 0

    transform_func = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    global global_latents, global_labels, global_mapping_records
    global_latents = latents
    global_labels = labels  
    global_mapping_records = mapping_records

    def save_checkpoint_on_sigint(signal_received, frame):
        """Signal handler for Ctrl+C - saves current progress"""
        print("\n[INFO] Ctrl+C detected! Saving checkpoint before exit...")
        try:
            if global_latents:
                latents_fixed = []
                for arr in global_latents:
                    arr = np.array(arr)
                    if arr.ndim == 3 and arr.shape[0] == 1:
                        arr = arr[0]
                    latents_fixed.append(arr)
                latents_arr = np.stack(latents_fixed, axis=0)
                np.save(latents_ckpt, latents_arr)
                print(f"[INFO] Saved {latents_arr.shape[0]} latents to checkpoint")
            if global_labels:
                np.save(labels_ckpt, np.array(global_labels))
                print(f"[INFO] Saved {len(global_labels)} labels to checkpoint")
            if global_mapping_records:
                pd.DataFrame(global_mapping_records).to_csv(mapping_ckpt, index=False)
                print(f"[INFO] Saved {len(global_mapping_records)} mapping records to checkpoint")
            print(f"[INFO] Checkpoint saved at {len(global_latents)} images. Exiting safely!")
        except Exception as e:
            print(f"[ERROR] Failed to save checkpoint on exit: {e}")
        exit(0)

    signal.signal(signal.SIGINT, save_checkpoint_on_sigint)

    total = len(df)
    processed_count = 0
    
    for idx in tqdm(range(start_idx, total), desc="Projecting to W-space", initial=start_idx, total=total):
        try:
            row = df.iloc[idx]
            
            img_path = os.path.join(img_dir, os.path.basename(row['file']))
            if not os.path.exists(img_path):
                print(f"[WARN] Missing image: {img_path}")
                continue

            label = row['race_7c']
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform_func(img).unsqueeze(0).to(device)
            
            w = projector.project_multistage(
                img_tensor, 
                verbose=(idx == start_idx), 
                iters_stage1=100, 
                iters_stage2=100
            )
            
            # Normalize latent shape to (16,512)
            w_np = w.detach().cpu().numpy()
            if w_np.shape[0] == 1:
                w_np = w_np[0]
            latents.append(w_np)
            labels.append(int(label))
            mapping_records.append({
                'latent_idx': len(latents) - 1,
                'file': row['file'],
                'train_csv_index': row.name
            })
            
            # Update global variables for signal handler
            global_latents = latents
            global_labels = labels
            global_mapping_records = mapping_records
            
            processed_count += 1
            
            # Save checkpoint every checkpoint_step images OR at the end
            if (processed_count % checkpoint_step == 0) or (idx == total - 1):
                try:
                    if latents:
                        latents_fixed = []
                        for arr in latents:
                            arr = np.array(arr)
                            if arr.ndim == 3 and arr.shape[0] == 1:
                                arr = arr[0]
                            latents_fixed.append(arr)
                        latents_arr = np.stack(latents_fixed, axis=0)
                        np.save(latents_ckpt, latents_arr)
                        np.save(labels_ckpt, np.array(labels))
                        pd.DataFrame(mapping_records).to_csv(mapping_ckpt, index=False)
                        print(f"[INFO] Checkpoint saved at index {idx + 1} ({latents_arr.shape[0]} total images)")
                except Exception as e:
                    print(f"[ERROR] Failed to save checkpoint: {e}")

        except Exception as e:
            print(f"[WARN] Failed to project image at index {idx}: {e}")
            continue

    # Save final results
    try:
        if latents:
            os.makedirs(os.path.dirname(out_latents), exist_ok=True)
            os.makedirs(os.path.dirname(out_labels), exist_ok=True) 
            os.makedirs(os.path.dirname(out_mapping), exist_ok=True)
            
            latents_fixed = []
            for arr in latents:
                arr = np.array(arr)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                latents_fixed.append(arr)
            latents_arr = np.stack(latents_fixed, axis=0)
            np.save(latents_ckpt, latents_arr)
            np.save(out_latents, latents_arr)
            print(f"[INFO] Saved {latents_arr.shape[0]} latents to file")
            np.save(out_labels, np.array(labels))
            pd.DataFrame(mapping_records).to_csv(out_mapping, index=False)
            
            print(f"[DONE] Successfully encoded {len(latents)} images.")
            print(f"Latents saved to: {out_latents}")
            print(f"Labels saved to: {out_labels}")
            print(f"Mapping saved to: {out_mapping}")
        else:
            print("[WARN] No images were successfully encoded!")
    except Exception as e:
        print(f"[ERROR] Failed to save final results: {e}")

def main():
    parser = ArgumentParser()
    parser.add_argument('--csv', type=str, default='data/splits/train.csv')
    parser.add_argument('--out_latents', type=str, default='latents/latents.npy')
    parser.add_argument('--out_labels', type=str, default='latents/labels.npy')
    parser.add_argument('--out_mapping', type=str, default='latents/latent_mapping.csv', help='Output latent mapping CSV')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--stylegan_weights', type=str, default='pretrained/stylegan3-t-ffhq-1024x1024.pkl')
    parser.add_argument('--num_samples', type=int, default=None, help='Number of samples to process (set to None to use all)')
    parser.add_argument('--img_dir', type=str, default='data/images/train', help='Directory containing images')
    parser.add_argument('--resume', action='store_true', help='Resume encoding from last checkpoint')
    parser.add_argument('--checkpoint_step', type=int, default=50, help='Save checkpoint every N images')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_latents), exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = torch.device(args.device)

    print(f"[INFO] Loading dataset from {args.csv}")
    df = pd.read_csv(args.csv).drop_duplicates(subset='file')
    
    # Balance dataset by race for direction training (optional based on num_samples)
    if args.num_samples is not None:
        race_counts = df['race_7c'].value_counts()
        min_samples_per_race = min(race_counts.min(), args.num_samples // 7)
        balanced_dfs = []
        for race in range(7):
            race_df = df[df['race_7c'] == race]
            if len(race_df) > 0:
                sampled = race_df.sample(min(len(race_df), min_samples_per_race), random_state=42)
                balanced_dfs.append(sampled)
        if balanced_dfs:
            df = pd.concat(balanced_dfs, ignore_index=True)
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
        print(f"[INFO] Using {len(df)} balanced samples")
        print(f"Race distribution: {df['race_7c'].value_counts().sort_index().tolist()}")
    else:
        print(f"[INFO] Using all {len(df)} samples from train.csv for encoding.")

    # Load StyleGAN3 generator
    print("[INFO] Starting improved projection with resume and checkpointing...")
    G = load_stylegan_generator(args.stylegan_weights, device)
    projector = ImprovedStyleGAN3Projector(G, device)
    trainer = BinaryRaceDirectionTrainer(device)

    # Use resume_encode_images for all encoding (with or without resume)
    resume_encode_images(
        df,
        projector,
        device,
        img_dir=args.img_dir,
        out_latents=args.out_latents,
        out_labels=args.out_labels,
        out_mapping=args.out_mapping,
        checkpoint_dir='latents',
        checkpoint_step=args.checkpoint_step
    )

    # Train directions after encoding is complete
    if os.path.exists(args.out_latents) and os.path.exists(args.out_labels):
        print("\n" + "="*60)
        print("🚀 STARTING DIRECTION TRAINING")
        print("="*60)
        
        print("[INFO] Loading latent codes for direction training...")
        latents = np.load(args.out_latents)
        labels = np.load(args.out_labels)
        print(f"[INFO] Latents shape: {latents.shape}, Labels shape: {labels.shape}")
        
        # Show class distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        print(f"[INFO] Class distribution:")
        for label, count in zip(unique_labels, counts):
            race_name = trainer.race_names.get(label, f"Unknown_{label}")
            print(f"   {label}: {race_name:15} - {count:4d} samples")
        
        print("\n[INFO] Training directions from saved latent codes...")
        num_successful = trainer.train_pairwise_directions(latents, labels, "editing_vectors")
        
        print("\n" + "="*60)
        print(f"🎉 DIRECTION TRAINING COMPLETE - {num_successful} successful directions")
        print("="*60)
    else:
        print("[WARN] No latent codes found to train directions on.")

    print(f"\n[DONE] All encoding/checkpoint/train done!")

if __name__ == '__main__':
    main()
import os
import torch
import numpy as np
from tqdm import tqdm
from torchvision.utils import save_image
import sys
import csv
from argparse import ArgumentParser
import itertools
import glob

# Setup proper paths for StyleGAN3
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
stylegan3_path = os.path.join(project_root, 'stylegan3')
sys.path.append(stylegan3_path)

# Now import StyleGAN3 modules with correct path resolution
try:
    from stylegan3.legacy import load_network_pkl
except ImportError:
    print("Error importing StyleGAN3 modules. Check your path setup.")
    sys.exit(1)


def load_latents_and_labels(latent_path, label_path):
    latents = np.load(latent_path)  # [N, 16, 512] or [N, 512]
    labels = np.load(label_path)    # [N]
    return latents, labels


def load_direction(path):
    direction = torch.load(path, map_location='cuda')  # [512]
    # Ensure it's 1D and normalize
    if direction.dim() > 1:
        direction = direction.squeeze()
    direction = direction / direction.norm()  # normalize direction vector
    return direction


def load_all_directions(base_dir):
    """Load all direction vectors from the editing_vectors folder including binary directions"""
    directions = {}
    
    # Traditional single-attribute directions
    traditional_attributes = ['race', 'age', 'gender']
    for attr in traditional_attributes:
        path = os.path.join(base_dir, f'{attr}.pt')
        if os.path.exists(path):
            directions[attr] = load_direction(path)
            print(f"[INFO] Loaded direction vector for {attr}, shape: {directions[attr].shape}")
        else:
            print(f"[WARNING] Traditional direction vector for {attr} not found at {path}")
    
    # Binary race directions (improved approach)
    binary_patterns = [
        'direction_White_to_Black.pt',
        'direction_White_to_Latino.pt', 
        'direction_White_to_EastAsian.pt',
        'direction_Black_to_Latino.pt',
        'direction_Black_to_EastAsian.pt',
        'direction_Latino_to_EastAsian.pt',
        'direction_ensemble_race.pt'
    ]
    
    binary_directions = {}
    for pattern in binary_patterns:
        path = os.path.join(base_dir, pattern)
        if os.path.exists(path):
            direction_name = pattern.replace('.pt', '').replace('direction_', '')
            binary_directions[direction_name] = load_direction(path)
            print(f"[INFO] Loaded binary direction: {direction_name}, shape: {binary_directions[direction_name].shape}")
    
    # If we have binary directions, prefer them over traditional race direction
    if binary_directions:
        directions['binary_race'] = binary_directions
        print(f"[INFO] Using {len(binary_directions)} binary race directions for better control")
    
    # Check for layer-specific directions (from improved encoding)
    layer_directions = {}
    for layer_file in glob.glob(os.path.join(base_dir, "race_w_layer_*.pt")):
        layer_num = layer_file.split('_layer_')[1].split('.pt')[0]
        layer_directions[f'race_layer_{layer_num}'] = load_direction(layer_file)
        print(f"[INFO] Loaded layer-specific direction: race_layer_{layer_num}")
    
    if layer_directions:
        directions['layer_specific'] = layer_directions
    
    return directions


def setup_stylegan3_generator(pkl_path, device):
    print(f"[INFO] Loading StyleGAN3 generator from {pkl_path}")
    with open(pkl_path, 'rb') as f:
        G = load_network_pkl(f)['G_ema'].to(device)  # type: ignore
    G.eval()
    return G


def detect_latent_space_type(latent):
    """Detect if latent is in Z-space or W-space and handle accordingly"""
    if latent.dim() == 3 and latent.shape[1] == 16:
        # W-space: [1, 16, 512]
        return 'w_space', latent
    elif latent.dim() == 2 and latent.shape[0] == 16:
        # W-space: [16, 512] -> [1, 16, 512]
        return 'w_space', latent.unsqueeze(0)
    elif latent.dim() == 1:
        # Z-space: [512] -> [1, 512]
        return 'z_space', latent.unsqueeze(0)
    elif latent.dim() == 2 and latent.shape[0] == 1:
        # Already batched Z-space: [1, 512]
        return 'z_space', latent
    else:
        raise ValueError(f"Unrecognized latent shape: {latent.shape}")


def apply_binary_race_direction(w_latent, binary_directions, target_race, source_race=None, alpha=3.0):
    """Apply specific binary race direction for precise control"""
    
    race_mapping = {
        0: "White", 1: "Black", 2: "Latino", 3: "EastAsian",
        4: "SoutheastAsian", 5: "Indian", 6: "MiddleEastern"
    }
    
    target_name = race_mapping.get(target_race, f"Race_{target_race}")
    source_name = race_mapping.get(source_race, "White") if source_race is not None else "White"
    
    # Look for specific binary direction
    direction_candidates = [
        f"{source_name}_to_{target_name}",
        f"{target_name}_to_{source_name}",  # Reverse direction
        "ensemble_race"  # Fallback to ensemble
    ]
    
    for candidate in direction_candidates:
        if candidate in binary_directions:
            direction = binary_directions[candidate]
            
            # If using reverse direction, negate alpha
            if candidate.endswith(f"to_{source_name}"):
                alpha = -alpha
            
            print(f"[DEBUG] Using binary direction: {candidate} with alpha={alpha}")
            
            # Apply direction to all W layers
            direction_expanded = direction.unsqueeze(0).unsqueeze(0)  # [1, 1, 512]
            w_modified = w_latent + alpha * direction_expanded
            
            return w_modified
    
    print(f"[WARNING] No suitable binary direction found for {source_name} -> {target_name}")
    return w_latent


def generate_counterfactuals_improved(decoder, latents, directions, output_dir, alphas, device, 
                                     original_labels=None, truncation_psi=0.6, use_binary_directions=True):
    """Improved counterfactual generation with binary directions support"""
    global metadata
    os.makedirs(output_dir, exist_ok=True)
    metadata = []
    
    # Move all directions to device
    for attr in directions:
        if isinstance(directions[attr], dict):  # Binary directions
            for sub_attr in directions[attr]:
                directions[attr][sub_attr] = directions[attr][sub_attr].to(device)
        else:  # Regular directions
            directions[attr] = directions[attr].to(device)
    
    # Race names for metadata
    race_names = {
        0: "White", 1: "Black", 2: "Latino", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    for idx, latent_np in enumerate(tqdm(latents, desc="Generating Improved CFs")):
        # Convert to tensor
        latent = torch.tensor(latent_np, dtype=torch.float32, device=device)
        print(f"[DEBUG] Processing latent {idx}, shape: {latent.shape}")
        
        try:
            # Detect latent space type and prepare
            space_type, w_orig = detect_latent_space_type(latent)
            
            if space_type == 'z_space':
                # Convert Z to W-space
                w_orig = decoder.mapping(w_orig, None, truncation_psi=truncation_psi)
            
            print(f"[DEBUG] Working in W-space with shape: {w_orig.shape}")
            
            # Generate the original image
            img_orig = decoder.synthesis(w_orig)
            img_orig = img_orig.clamp(-1, 1)
            
            save_path_orig = os.path.join(output_dir, f"{idx:05d}_original.png")
            save_image((img_orig + 1) / 2, save_path_orig)
            
            original_race = int(original_labels[idx]) if original_labels is not None else -1
            original_race_name = race_names.get(original_race, "Unknown")
            
            # Base metadata structure (ensure all entries have same fields)
            base_metadata = {
                'file_name': os.path.basename(save_path_orig),
                'latent_id': idx,
                'label_orig': original_race,
                'race_name_orig': original_race_name,
                'transformation': 'original',
                'alpha_value': 0,
                'type': 'original',
                'target_race': None,
                'target_race_name': None
            }
            metadata.append(base_metadata)
            
        except Exception as e:
            print(f"[ERROR] Failed to generate original image for latent {idx}: {e}")
            continue
        
        # Generate race transformations
        if 'binary_race' in directions and use_binary_directions:
            print(f"[INFO] Using binary race directions for precise control")
            binary_directions = directions['binary_race']
            
            # Generate transformations to different races
            target_races = [0, 1, 2, 3]  # White, Black, Latino, East Asian
            alpha_values = alphas if isinstance(alphas, list) else [-4, -2, 2, 4, 6]
            
            for target_race in target_races:
                if target_race == original_race:
                    continue  # Skip same race
                    
                for alpha in alpha_values:
                    if alpha == 0:
                        continue
                        
                    try:
                        w_cf = apply_binary_race_direction(
                            w_orig.clone(), binary_directions, target_race, original_race, alpha
                        )
                        
                        # Clamp to prevent artifacts
                        w_cf = torch.clamp(w_cf, -10, 10)
                        
                        # Generate counterfactual image
                        img_cf = decoder.synthesis(w_cf)
                        img_cf = img_cf.clamp(-1, 1)
                        
                        # Save image
                        target_race_name = race_names.get(target_race, f"Race_{target_race}")
                        save_path = os.path.join(output_dir, 
                                               f"{idx:05d}_to_{target_race_name}_alpha{alpha:+.1f}.png")
                        save_image((img_cf + 1) / 2, save_path)
                        
                        # Add metadata with consistent structure
                        cf_metadata = {
                            'file_name': os.path.basename(save_path),
                            'latent_id': idx,
                            'label_orig': original_race,
                            'race_name_orig': original_race_name,
                            'transformation': f"{original_race_name}_to_{target_race_name}",
                            'alpha_value': alpha,
                            'type': 'counterfactual',
                            'target_race': target_race,
                            'target_race_name': target_race_name
                        }
                        metadata.append(cf_metadata)
                        
                    except Exception as e:
                        print(f"[ERROR] Failed binary transformation {original_race}->{target_race}, alpha={alpha}: {e}")
                        continue
        
        # Fallback to traditional directions if available
        elif 'race' in directions:
            print(f"[INFO] Using traditional race direction")
            race_direction = directions['race']
            alpha_values = alphas if isinstance(alphas, list) else [-6, -3, 0, 3, 6]
            
            for alpha in alpha_values:
                if alpha == 0:
                    continue
                    
                try:
                    w_cf = w_orig.clone()
                    
                    # Apply traditional direction
                    direction_expanded = race_direction.unsqueeze(0).unsqueeze(0)
                    w_cf = w_cf + alpha * direction_expanded
                    w_cf = torch.clamp(w_cf, -10, 10)
                    
                    # Generate image
                    img_cf = decoder.synthesis(w_cf)
                    img_cf = img_cf.clamp(-1, 1)
                    
                    # Save image
                    save_path = os.path.join(output_dir, f"{idx:05d}_race_alpha{alpha:+.1f}.png")
                    save_image((img_cf + 1) / 2, save_path)
                    
                    # Add metadata with consistent structure
                    cf_metadata = {
                        'file_name': os.path.basename(save_path),
                        'latent_id': idx,
                        'label_orig': original_race,
                        'race_name_orig': original_race_name,
                        'transformation': f"race_direction",
                        'alpha_value': alpha,
                        'type': 'counterfactual',
                        'target_race': None,
                        'target_race_name': None
                    }
                    metadata.append(cf_metadata)
                    
                except Exception as e:
                    print(f"[ERROR] Failed traditional race transformation, alpha={alpha}: {e}")
                    continue
        
        # Generate other attribute transformations (age, gender) if available
        other_attrs = ['age', 'gender']
        for attr in other_attrs:
            if attr in directions:
                print(f"[INFO] Generating {attr} transformations")
                attr_direction = directions[attr]
                attr_alphas = [-3, -1.5, 1.5, 3] if attr == 'gender' else [-4, -2, 2, 4]
                
                for alpha in attr_alphas:
                    try:
                        w_cf = w_orig.clone()
                        direction_expanded = attr_direction.unsqueeze(0).unsqueeze(0)
                        w_cf = w_cf + alpha * direction_expanded
                        w_cf = torch.clamp(w_cf, -8, 8)
                        
                        img_cf = decoder.synthesis(w_cf)
                        img_cf = img_cf.clamp(-1, 1)
                        
                        save_path = os.path.join(output_dir, f"{idx:05d}_{attr}_alpha{alpha:+.1f}.png")
                        save_image((img_cf + 1) / 2, save_path)
                        
                        # Add metadata with consistent structure
                        cf_metadata = {
                            'file_name': os.path.basename(save_path),
                            'latent_id': idx,
                            'label_orig': original_race,
                            'race_name_orig': original_race_name,
                            'transformation': f"{attr}_direction",
                            'alpha_value': alpha,
                            'type': 'counterfactual',
                            'target_race': None,
                            'target_race_name': None
                        }
                        metadata.append(cf_metadata)
                        
                    except Exception as e:
                        print(f"[ERROR] Failed {attr} transformation, alpha={alpha}: {e}")
                        continue

def main():
    parser = ArgumentParser()
    parser.add_argument('--latent_path', type=str, default='latents/improved_latents.npy')
    parser.add_argument('--label_path', type=str, default='latents/improved_labels.npy')
    parser.add_argument('--directions_dir', type=str, default='editing_vectors')
    parser.add_argument('--output_dir', type=str, default='counterfactuals/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--decoder_ckpt', type=str, default='pretrained/stylegan3-t-ffhq-1024x1024.pkl')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to generate')
    parser.add_argument('--truncation_psi', type=float, default=0.6, help='Truncation psi for StyleGAN3')
    parser.add_argument('--custom_alphas', type=str, default=None, 
                       help='Custom alpha values as comma-separated list, e.g., "-4,-2,0,2,4"')
    parser.add_argument('--use_binary_directions', action='store_true', default=True,
                       help='Use binary race directions for better control')
    parser.add_argument('--target_races', type=str, default='0,1,2,3',
                       help='Comma-separated target race IDs (0=White, 1=Black, 2=Latino, 3=EastAsian)')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print("[INFO] Loading latent codes and labels...")
    latents, labels = load_latents_and_labels(args.latent_path, args.label_path)
    print(f"[DEBUG] Loaded latents shape: {latents.shape}")
    print(f"[DEBUG] Loaded labels shape: {labels.shape}")
    
    latents = latents[:args.num_samples]
    labels = labels[:args.num_samples]

    print("[INFO] Loading improved direction vectors...")
    directions = load_all_directions(args.directions_dir)
    
    if not directions:
        print("[ERROR] No direction vectors found. Please run encode_latents.py first to generate directions.")
        return

    print("[INFO] Setting up StyleGAN3 decoder...")
    decoder = setup_stylegan3_generator(args.decoder_ckpt, device)

    # Setup alpha values
    if args.custom_alphas:
        alphas = [float(x.strip()) for x in args.custom_alphas.split(',')]
        print(f"[INFO] Using custom alpha values: {alphas}")
    else:
        alphas = [-6, -4, -2, 2, 4, 6]  # Default range for improved control
        print(f"[INFO] Using default alpha values: {alphas}")
    
    print(f"[INFO] Generating improved counterfactual images...")
    print(f"[INFO] Binary directions available: {'binary_race' in directions}")
    print(f"[INFO] Traditional directions available: {[k for k in directions.keys() if k not in ['binary_race', 'layer_specific']]}")
    
    generate_counterfactuals_improved(
        decoder, latents, directions, args.output_dir, alphas, device, 
        original_labels=labels, truncation_psi=args.truncation_psi,
        use_binary_directions=args.use_binary_directions
    )

    # Save enhanced metadata to CSV with dynamic fieldnames
    if 'metadata' in globals() and metadata:
        # Collect all possible fieldnames from all metadata entries
        all_fieldnames = set()
        for entry in metadata:
            all_fieldnames.update(entry.keys())
        
        # Define the order of fieldnames (important ones first)
        ordered_fieldnames = [
            'file_name', 'latent_id', 'label_orig', 'race_name_orig', 
            'transformation', 'alpha_value', 'type'
        ]
        
        # Add any additional fieldnames that exist
        additional_fields = sorted(all_fieldnames - set(ordered_fieldnames))
        fieldnames = ordered_fieldnames + additional_fields
        
        # Ensure all entries have all fieldnames (fill missing with None)
        for entry in metadata:
            for field in fieldnames:
                if field not in entry:
                    entry[field] = None
        
        csv_path = os.path.join(args.output_dir, 'metadata_improved.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metadata)
        
        print(f"[INFO] Enhanced metadata saved to: {csv_path}")
        print(f"[INFO] Fieldnames used: {fieldnames}")
        
        # Print summary statistics
        total_images = len(metadata)
        originals = len([m for m in metadata if m['type'] == 'original'])
        counterfactuals = len([m for m in metadata if m['type'] == 'counterfactual'])
        
        print(f"\n[SUMMARY]")
        print(f"Total images generated: {total_images}")
        print(f"Original images: {originals}")
        print(f"Counterfactual images: {counterfactuals}")
        
        # Count transformations
        transformations = {}
        for m in metadata:
            if m['type'] == 'counterfactual':
                trans = m.get('transformation', 'unknown')
                transformations[trans] = transformations.get(trans, 0) + 1
        
        print(f"Transformation breakdown:")
        for trans, count in transformations.items():
            print(f"  {trans}: {count} images")
        
        # Count by target race if available
        target_race_counts = {}
        for m in metadata:
            if m['type'] == 'counterfactual' and m.get('target_race_name'):
                target = m.get('target_race_name', 'unknown')
                target_race_counts[target] = target_race_counts.get(target, 0) + 1
        
        if target_race_counts:
            print(f"Target race breakdown:")
            for target, count in target_race_counts.items():
                print(f"  {target}: {count} images")

    print(f"[DONE] All improved counterfactuals saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
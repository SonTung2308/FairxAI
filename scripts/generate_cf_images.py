import os
import torch
import numpy as np
from tqdm import tqdm
from torchvision.utils import save_image
import sys
import csv
import pandas as pd
import json
from argparse import ArgumentParser
import itertools
import glob
import random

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
        'direction_Latino_to_EastAsian.pt'
    ]
    
    binary_directions = {}
    for pattern in binary_patterns:
        path = os.path.join(base_dir, pattern)
        if os.path.exists(path):
            direction_name = pattern.replace('.pt', '').replace('direction_', '')
            binary_directions[direction_name] = load_direction(path)
            print(f"[INFO] Loaded binary direction: {direction_name}, shape: {binary_directions[direction_name].shape}")
    
    # If we have binary directions, add them to directions
    if binary_directions:
        directions['binary_race'] = binary_directions
        print(f"[INFO] Using {len(binary_directions)} binary race directions for precise control")
    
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


def select_race_directions(original_race, binary_directions):
    """Select 3 different race transformation directions based on original race"""
    race_mapping = {
        0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    original_race_name = race_mapping.get(original_race, "Unknown")
    
    # Available direction patterns
    available_directions = [
        'White_to_Black', 'White_to_Latino', 'White_to_EastAsian',
        'Black_to_Latino', 'Black_to_EastAsian', 'Latino_to_EastAsian'
    ]
    
    # Filter directions that are available in binary_directions
    valid_directions = [d for d in available_directions if d in binary_directions]
    
    # Select 3 directions strategically
    selected_directions = []
    
    if original_race == 0:  # White
        # Priority: White to others
        preferred = ['White_to_Black', 'White_to_Latino', 'White_to_EastAsian']
        selected_directions = [d for d in preferred if d in valid_directions][:3]
    elif original_race == 1:  # Black
        # Priority: Black to others, then reverse White directions
        preferred = ['Black_to_Latino', 'Black_to_EastAsian', 'White_to_Black']
        selected_directions = [d for d in preferred if d in valid_directions][:3]
    elif original_race == 2:  # Latino
        # Priority: Latino to others, then reverse directions
        preferred = ['Latino_to_EastAsian', 'Black_to_Latino', 'White_to_Latino']
        selected_directions = [d for d in preferred if d in valid_directions][:3]
    elif original_race == 3:  # East Asian
        # Priority: Reverse directions involving EastAsian
        preferred = ['White_to_EastAsian', 'Black_to_EastAsian', 'Latino_to_EastAsian']
        selected_directions = [d for d in preferred if d in valid_directions][:3]
    
    # If we don't have enough specific directions, fill with any available
    if len(selected_directions) < 3:
        remaining = [d for d in valid_directions if d not in selected_directions]
        selected_directions.extend(remaining[:3-len(selected_directions)])
    
    # Ensure we have exactly 3 directions
    selected_directions = selected_directions[:3]
    
    return selected_directions


def apply_race_direction(w_latent, direction, alpha=6.0, reverse=False):
    """Apply race direction with optional reversal"""
    if reverse:
        alpha = -alpha
    
    direction_expanded = direction.unsqueeze(0).unsqueeze(0)  # [1, 1, 512]
    w_modified = w_latent + alpha * direction_expanded
    return w_modified


def determine_transformation_details(direction_name, original_race, reverse=False):
    """Determine target race and transformation name based on direction"""
    race_mapping = {
        0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    original_race_name = race_mapping.get(original_race, "Unknown")
    
    # Parse direction to determine target
    if not reverse:
        if "White_to_Black" in direction_name:
            target_race, target_name = 1, "Black"
        elif "White_to_Latino" in direction_name:
            target_race, target_name = 2, "Latino_Hispanic"
        elif "White_to_EastAsian" in direction_name:
            target_race, target_name = 3, "East_Asian"
        elif "Black_to_Latino" in direction_name:
            target_race, target_name = 2, "Latino_Hispanic"
        elif "Black_to_EastAsian" in direction_name:
            target_race, target_name = 3, "East_Asian"
        elif "Latino_to_EastAsian" in direction_name:
            target_race, target_name = 3, "East_Asian"
        else:
            target_race, target_name = None, "Unknown"
    else:
        # For reverse directions, swap source and target
        if "White_to_Black" in direction_name:
            target_race, target_name = 0, "White"
        elif "White_to_Latino" in direction_name:
            target_race, target_name = 0, "White"
        elif "White_to_EastAsian" in direction_name:
            target_race, target_name = 0, "White"
        elif "Black_to_Latino" in direction_name:
            target_race, target_name = 1, "Black"
        elif "Black_to_EastAsian" in direction_name:
            target_race, target_name = 1, "Black"
        elif "Latino_to_EastAsian" in direction_name:
            target_race, target_name = 2, "Latino_Hispanic"
        else:
            target_race, target_name = None, "Unknown"
    
    transformation = f"{original_race_name}_to_{target_name}"
    return target_race, target_name, transformation


def generate_five_counterfactuals(decoder, latents, directions, output_dir, device, 
                                 original_labels=None, truncation_psi=0.6, train_df=None, cf_plan=None,
                                 processed_subjects=None, existing_metadata=None):
    """Generate counterfactual images based on planning data"""
    global metadata
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize metadata from existing data if resuming
    if existing_metadata is not None:
        metadata = existing_metadata.to_dict('records')
        print(f"[INFO] Loaded {len(metadata)} existing metadata entries")
    else:
        metadata = []
        
    if processed_subjects is None:
        processed_subjects = set()
    
    # Statistics tracking
    cf_generated_by_race = {}
    cf_needed_by_race = {}
    
    if cf_plan:
        for race_name, plan in cf_plan['cf_plan'].items():
            cf_needed_by_race[race_name] = plan.get('needed_cf_total', 0)
            cf_generated_by_race[race_name] = 0
    
    # Move all directions to device
    for attr in directions:
        if isinstance(directions[attr], dict):  # Binary directions
            for sub_attr in directions[attr]:
                directions[attr][sub_attr] = directions[attr][sub_attr].to(device)
        else:  # Regular directions
            directions[attr] = directions[attr].to(device)
    
    # Race names for metadata
    race_names = {
        0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    # Gender names
    gender_names = {0: "Male", 1: "Female"}
    
    total_processed = 0
    total_skipped = 0
    
    # Calculate the remaining CFs to generate
    if cf_plan:
        remaining_cfs = sum(max(0, cf_needed_by_race[race] - cf_generated_by_race[race]) 
                           for race in cf_needed_by_race)
    else:
        remaining_cfs = len(latents)
    
    # Initialize a single progress bar for the entire process
    pbar = tqdm(total=remaining_cfs, desc="Generating counterfactual images")
    
    # Keep track of total CFs generated in this run
    total_cfs_generated = 0
    
    for idx, latent_np in enumerate(latents):
        # Skip already processed subjects
        if idx in processed_subjects:
            continue
            
        # Check if we have reached our quota for all race groups
        all_quotas_reached = all(
            generated >= needed for race, (generated, needed) in 
            [(r, (cf_generated_by_race.get(r, 0), cf_needed_by_race.get(r, 0))) 
             for r in cf_needed_by_race]
        )
        
        if all_quotas_reached:
            print(f"[INFO] All CF quotas reached. Stopping generation.")
            break
            
        # Check if we should generate CF for this image
        should_generate, num_cfs_needed = should_generate_cf_for_image(
            train_df, idx, cf_plan, cf_generated_by_race
        )
        
        if not should_generate:
            total_skipped += 1
            print(f"[SKIP] Image {idx}: No CF needed based on planning")
            continue
        
        # Get metadata from train.csv
        original_race, original_gender, original_age = get_image_metadata_from_csv(train_df, idx)
        if original_race is None:
            total_skipped += 1
            print(f"[SKIP] Image {idx}: Could not get metadata from train.csv")
            continue
        
        # Check if we still need CFs for this race group
        race_name = race_names.get(original_race, "Unknown")
        if cf_plan and race_name in cf_needed_by_race:
            if cf_generated_by_race[race_name] >= cf_needed_by_race[race_name]:
                total_skipped += 1
                print(f"[SKIP] Image {idx}: Race {race_name} quota already filled")
                continue
        # Convert to tensor
        latent = torch.tensor(latent_np, dtype=torch.float32, device=device)
        print(f"[DEBUG] Processing latent {idx}, shape: {latent.shape}, race: {race_name}")
        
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
            
            # Save original with standard naming
            save_path_orig = os.path.join(output_dir, f"{idx:05d}.jpg")
            save_image((img_orig + 1) / 2, save_path_orig)
            
            original_race_name = race_names.get(original_race, "Unknown")
            
            # Add original image metadata
            base_metadata = {
                'file': os.path.basename(save_path_orig),
                'subject_id': idx,
                'race': original_race,
                'gender': original_gender,
                'age': original_age,
                'is_cf': False,
                'cf_type': None,
                'cf_strength': None,
                'race_name': original_race_name,
                'gender_name': gender_names.get(original_gender, "Unknown")
            }
            metadata.append(base_metadata)
            
        except Exception as e:
            print(f"[ERROR] Failed to generate original image for latent {idx}: {e}")
            total_skipped += 1
            continue
        
        # Generate counterfactual images based on planning
        cf_counter = 0
        max_cfs = num_cfs_needed
        
        # Track CFs generated for this image
        cfs_generated_this_image = 0
        
        # 3 race transformations
        if 'binary_race' in directions and cf_counter < max_cfs:
            binary_directions = directions['binary_race']
            selected_race_directions = select_race_directions(original_race, binary_directions)
            
            race_cfs_to_generate = min(3, max_cfs - cf_counter)
            
            for i in range(min(len(selected_race_directions), race_cfs_to_generate)):
                direction_name = selected_race_directions[i]
                
                try:
                    direction = binary_directions[direction_name]
                    
                    # Determine if we need to reverse the direction
                    reverse = False
                    original_race_name_clean = race_names.get(original_race, "Unknown")
                    
                    # Check if this direction naturally starts from our race
                    if not direction_name.startswith(original_race_name_clean.replace("_", "") + "_to_"):
                        reverse = True
                    
                    # Apply transformation
                    w_cf = apply_race_direction(w_orig.clone(), direction, alpha=6.0, reverse=reverse)
                    w_cf = torch.clamp(w_cf, -10, 10)
                    
                    # Generate image
                    img_cf = decoder.synthesis(w_cf)
                    img_cf = img_cf.clamp(-1, 1)
                    
                    # Save image with cf naming
                    save_path_cf = os.path.join(output_dir, f"{idx:05d}_cf{cf_counter}.jpg")
                    save_image((img_cf + 1) / 2, save_path_cf)
                    
                    # Determine target race and transformation details
                    target_race, target_name, transformation = determine_transformation_details(
                        direction_name, original_race, reverse
                    )
                    
                    # Add metadata
                    cf_metadata = {
                        'file': os.path.basename(save_path_cf),
                        'subject_id': idx,
                        'race': target_race if target_race is not None else original_race,
                        'gender': original_gender,  # Keep original gender
                        'age': original_age,        # Keep original age
                        'is_cf': True,
                        'cf_type': 'race',
                        'cf_strength': 'strong',
                        'race_name': target_name,
                        'gender_name': gender_names.get(original_gender, "Unknown")
                    }
                    metadata.append(cf_metadata)
                    cf_counter += 1
                    cfs_generated_this_image += 1
                    
                    print(f"[INFO] Generated race CF {cf_counter}: {transformation}")
                    
                except Exception as e:
                    print(f"[ERROR] Failed race transformation {direction_name}: {e}")
                    continue
        
        # 1 gender transformation
        if 'gender' in directions and cf_counter < max_cfs:
            try:
                gender_direction = directions['gender']
                
                # Apply gender transformation
                w_cf = w_orig.clone()
                direction_expanded = gender_direction.unsqueeze(0).unsqueeze(0)
                w_cf = w_cf + 6.0 * direction_expanded  # Positive for gender flip
                w_cf = torch.clamp(w_cf, -8, 8)
                
                # Generate image
                img_cf = decoder.synthesis(w_cf)
                img_cf = img_cf.clamp(-1, 1)
                
                # Save image
                save_path_cf = os.path.join(output_dir, f"{idx:05d}_cf{cf_counter}.jpg")
                save_image((img_cf + 1) / 2, save_path_cf)
                
                # Flip gender
                target_gender = 1 - original_gender
                
                # Add metadata
                cf_metadata = {
                    'file': os.path.basename(save_path_cf),
                    'subject_id': idx,
                    'race': original_race,           # Keep original race
                    'gender': target_gender,
                    'age': original_age,            # Keep original age
                    'is_cf': True,
                    'cf_type': 'gender',
                    'cf_strength': 'strong',
                    'race_name': original_race_name,
                    'gender_name': gender_names.get(target_gender, "Unknown")
                }
                metadata.append(cf_metadata)
                cf_counter += 1
                cfs_generated_this_image += 1
                
                print(f"[INFO] Generated gender CF {cf_counter}: {gender_names.get(original_gender)} -> {gender_names.get(target_gender)}")
                
            except Exception as e:
                print(f"[ERROR] Failed gender transformation: {e}")
        
        # 1 age transformation
        if 'age' in directions and cf_counter < max_cfs:
            try:
                age_direction = directions['age']
                
                # Randomly choose to make younger or older
                make_older = random.choice([True, False])
                alpha = 6.0 if make_older else -6.0
                
                # Apply age transformation
                w_cf = w_orig.clone()
                direction_expanded = age_direction.unsqueeze(0).unsqueeze(0)
                w_cf = w_cf + alpha * direction_expanded
                w_cf = torch.clamp(w_cf, -8, 8)
                
                # Generate image
                img_cf = decoder.synthesis(w_cf)
                img_cf = img_cf.clamp(-1, 1)
                
                # Save image
                save_path_cf = os.path.join(output_dir, f"{idx:05d}_cf{cf_counter}.jpg")
                save_image((img_cf + 1) / 2, save_path_cf)
                
                # Estimate target age
                target_age = original_age + (15 if make_older else -15)
                target_age = max(5, min(80, target_age))  # Clamp age to reasonable range
                
                strength = "strong-older" if make_older else "strong-younger"
                
                # Add metadata
                cf_metadata = {
                    'file': os.path.basename(save_path_cf),
                    'subject_id': idx,
                    'race': original_race,           # Keep original race
                    'gender': original_gender,       # Keep original gender
                    'age': target_age,
                    'is_cf': True,
                    'cf_type': 'age',
                    'cf_strength': strength,
                    'race_name': original_race_name,
                    'gender_name': gender_names.get(original_gender, "Unknown")
                }
                metadata.append(cf_metadata)
                cf_counter += 1
                cfs_generated_this_image += 1
                
                print(f"[INFO] Generated age CF {cf_counter}: {original_age} -> {target_age} ({strength})")
                
            except Exception as e:
                print(f"[ERROR] Failed age transformation: {e}")
        
        # Update statistics for this race group
        if cf_plan and race_name in cf_generated_by_race:
            cf_generated_by_race[race_name] += cfs_generated_this_image
            remaining = cf_needed_by_race[race_name] - cf_generated_by_race[race_name]
            percentage = (cf_generated_by_race[race_name] / cf_needed_by_race[race_name] * 100) if cf_needed_by_race[race_name] > 0 else 0
            
            # Print compact progress information without new line
            print(f"[PROGRESS] Race {race_name}: {cf_generated_by_race[race_name]}/{cf_needed_by_race[race_name]} ({percentage:.1f}%)", end="\r")
        
        total_processed += 1
        total_cfs_generated += cfs_generated_this_image
        
        # Update the progress bar
        if cf_plan:
            pbar.n = total_cfs_generated
            pbar.set_postfix({"Processed": total_processed, "Race": race_name})
            pbar.update(0)  # Force refresh without incrementing
        else:
            pbar.update(1)
    
    # Close the progress bar
    pbar.close()
    
    # Print final statistics
    print(f"\n[SUMMARY] CF Generation Complete")
    print(f"Total images processed: {total_processed}")
    print(f"Total images skipped: {total_skipped}")
    
    if cf_plan:
        print(f"\n[CF COMPLETION REPORT]")
        total_needed = sum(cf_needed_by_race.values())
        total_generated = sum(cf_generated_by_race.values())
        overall_percentage = (total_generated / total_needed * 100) if total_needed > 0 else 0
        print(f"Overall: {total_generated}/{total_needed} ({overall_percentage:.1f}%)")
        
        print(f"\nCF Generation by Race Group:")
        for race_name in sorted(cf_generated_by_race.keys()):
            generated = cf_generated_by_race[race_name]
            needed = cf_needed_by_race[race_name]
            percentage = (generated / needed * 100) if needed > 0 else 0
            print(f"  {race_name}: {generated}/{needed} ({percentage:.1f}%)")


def load_cf_planning(planning_file):
    """Load CF generation planning from JSON file"""
    if not os.path.exists(planning_file):
        print(f"[WARNING] CF planning file not found: {planning_file}")
        return None
    
    with open(planning_file, 'r') as f:
        planning_data = json.load(f)
    
    print(f"[INFO] Loaded CF planning from: {planning_file}")
    return planning_data

def load_train_data_mapping(data_dir):
    """Load train.csv to get image metadata mapping"""
    train_csv_path = os.path.join(data_dir, 'splits', 'train.csv')
    
    if not os.path.exists(train_csv_path):
        print(f"[ERROR] Train CSV not found: {train_csv_path}")
        return None
    
    # Read train.csv with proper column names
    df = pd.read_csv(train_csv_path)
    print(f"[INFO] Loaded train.csv with {len(df)} samples")
    print(f"[INFO] CSV columns: {df.columns.tolist()}")
    
    return df

def get_image_metadata_from_csv(train_df, image_index):
    """Get race, gender, age metadata for an image from train.csv"""
    if train_df is None or image_index >= len(train_df):
        return None, None, None
    
    row = train_df.iloc[image_index]
    
    # Race mapping (race_7c column)
    race = int(row['race_7c'])
    
    # Gender mapping 
    gender = int(row['gender'])
    
    # Age mapping - convert to age group
    age_value = int(row['age'])
    age_mapping = {
        0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29",
        4: "30-39", 5: "40-49", 6: "50-59", 7: "60-69", 8: "70+"
    }
    
    return race, gender, age_value

def should_generate_cf_for_image(train_df, image_index, cf_plan, cf_generated_by_race=None):
    """Check if we should generate CF for this image based on planning"""
    if cf_plan is None:
        return True, 5  # Default to 5 CFs if no planning
    
    race, gender, age = get_image_metadata_from_csv(train_df, image_index)
    if race is None:
        return False, 0
    
    # Race name mapping
    race_names = {
        0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    race_name = race_names.get(race, "Unknown")
    
    # Check if this race group needs CFs
    race_plan = cf_plan['cf_plan'].get(race_name)
    if race_plan is None:
        return False, 0
    
    needed_cf_total = race_plan.get('needed_cf_total', 0)
    if needed_cf_total <= 0:
        return False, 0
    
    # Check if quota reached for this race
    if cf_generated_by_race is not None:
        generated = cf_generated_by_race.get(race_name, 0)
        if generated >= needed_cf_total:
            return False, 0
        
        # If we're close to quota, adjust the number of CFs to generate
        remaining = needed_cf_total - generated
        cf_per_image = min(race_plan.get('cf_per_image', 5), remaining)
        return True, cf_per_image
    
    cf_per_image = race_plan.get('cf_per_image', 5)
    return True, cf_per_image


def load_existing_metadata(output_dir):
    """Load existing metadata from train_cf.csv to resume generation"""
    csv_path = os.path.join(output_dir, 'train_cf.csv')
    if not os.path.exists(csv_path):
        print(f"[INFO] No existing metadata found at {csv_path}")
        return None, {}
    
    print(f"[INFO] Loading existing metadata from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Count CFs by race
    cf_counts = {}
    cf_entries = df[df['is_cf'] == True]
    for race_name, group in cf_entries.groupby('race_name'):
        cf_counts[race_name] = len(group)
    
    # Find processed subject IDs
    processed_subjects = set(df['subject_id'].unique())
    
    print(f"[INFO] Found {len(df)} total images, {len(processed_subjects)} subjects")
    print(f"[INFO] CF counts by race: {cf_counts}")
    
    return df, processed_subjects


def main():
    parser = ArgumentParser()
    parser.add_argument('--latent_path', type=str, default='latents/improved_latents.npy')
    parser.add_argument('--label_path', type=str, default='latents/improved_labels.npy')
    parser.add_argument('--directions_dir', type=str, default='editing_vectors')
    parser.add_argument('--output_dir', type=str, default='counterfactuals/')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory containing train.csv')
    parser.add_argument('--cf_planning_file', type=str, default='results/cf_planning/cf_generation_plan.json', help='CF planning file')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--decoder_ckpt', type=str, default='pretrained/stylegan3-t-ffhq-1024x1024.pkl')
    parser.add_argument('--truncation_psi', type=float, default=0.6, help='Truncation psi for StyleGAN3')
    parser.add_argument('--resume', action='store_true', help='Resume from last run by reading existing CSV metadata')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print("[INFO] Loading latent codes and labels...")
    latents, labels = load_latents_and_labels(args.latent_path, args.label_path)
    print(f"[DEBUG] Loaded latents shape: {latents.shape}")
    print(f"[DEBUG] Loaded labels shape: {labels.shape}")
    
    print("[INFO] Loading CF planning data...")
    cf_plan = load_cf_planning(args.cf_planning_file)
    if not cf_plan:
        print("[WARNING] No CF planning data found. Processing will continue but without balancing.")
    
    print("[INFO] Loading train.csv for metadata...")
    train_df = load_train_data_mapping(args.data_dir)
    if train_df is None:
        print("[ERROR] Failed to load train.csv. Cannot proceed without metadata.")
        return

    print("[INFO] Loading direction vectors...")
    directions = load_all_directions(args.directions_dir)
    
    if not directions:
        print("[ERROR] No direction vectors found. Please run encode_latents.py first to generate directions.")
        return

    print("[INFO] Setting up StyleGAN3 decoder...")
    decoder = setup_stylegan3_generator(args.decoder_ckpt, device)
    
    # Load existing metadata if resuming
    existing_metadata, processed_subjects = (None, {}) if not args.resume else load_existing_metadata(args.output_dir)
    
    print(f"[INFO] Generating counterfactual images based on planning...")
    print(f"[INFO] Available directions: {list(directions.keys())}")
    
    # Calculate planned total CFs needed
    total_cfs_needed = 0
    if cf_plan:
        # Initialize quota tracking
        cf_needed_by_race = {}
        cf_generated_by_race = {}
        
        for race_name, plan in cf_plan['cf_plan'].items():
            needed = plan.get('needed_cf_total', 0)
            total_cfs_needed += needed
            cf_needed_by_race[race_name] = needed
            cf_generated_by_race[race_name] = 0
            if needed > 0:
                print(f"  {race_name}: {needed} CFs needed")
        print(f"  Total: {total_cfs_needed} CFs needed to balance dataset")
    
    # Load existing metadata if resuming
    existing_metadata = None
    processed_subjects = set()
    if args.resume:
        existing_metadata, processed_subjects = load_existing_metadata(args.output_dir)
        
        # Update the generation quotas if resuming
        if existing_metadata is not None and cf_plan:
            print("[INFO] Adjusting quotas based on existing CF images...")
            for race_name in cf_generated_by_race.keys():
                # Get the count of CFs already generated for this race
                existing_count = 0
                if existing_metadata is not None:
                    race_cfs = existing_metadata[
                        (existing_metadata['is_cf'] == True) & 
                        (existing_metadata['race_name'] == race_name)
                    ]
                    if not race_cfs.empty:
                        existing_count = len(race_cfs)
                        
                # Update the quota
                cf_generated_by_race[race_name] = existing_count
                print(f"  {race_name}: {existing_count}/{cf_needed_by_race[race_name]} already generated")
    
    generate_five_counterfactuals(
        decoder, latents, directions, args.output_dir, device, 
        original_labels=labels, truncation_psi=args.truncation_psi,
        train_df=train_df, cf_plan=cf_plan,
        processed_subjects=processed_subjects, existing_metadata=existing_metadata
    )
    
    # Save metadata to CSV
    if 'metadata' in globals() and metadata:
        csv_path = os.path.join(args.output_dir, 'train_cf.csv')
        
        # Define fieldnames in the required order
        fieldnames = [
            'file', 'subject_id', 'race', 'gender', 'age', 
            'is_cf', 'cf_type', 'cf_strength', 'race_name', 'gender_name'
        ]
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metadata)
        
        print(f"[INFO] Metadata saved to: {csv_path}")
        
        # Print summary statistics
        total_images = len(metadata)
        originals = len([m for m in metadata if not m['is_cf']])
        counterfactuals = len([m for m in metadata if m['is_cf']])
        
        print(f"\n[SUMMARY]")
        print(f"Total images generated: {total_images}")
        print(f"Original images: {originals}")
        print(f"Counterfactual images: {counterfactuals}")
        print(f"CF per original: {counterfactuals / originals if originals > 0 else 0:.1f}")
        
        # Count by CF type
        cf_types = {}
        for m in metadata:
            if m['is_cf']:
                cf_type = m.get('cf_type', 'unknown')
                cf_types[cf_type] = cf_types.get(cf_type, 0) + 1
        
        print(f"CF breakdown by type:")
        for cf_type, count in cf_types.items():
            print(f"  {cf_type}: {count} images")

    print(f"[DONE] All counterfactuals saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
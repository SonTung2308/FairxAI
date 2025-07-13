import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torchvision.utils import save_image

# ==== CONFIG ====
LATENTS_PATH = 'latents/latents.npy'
MAPPING_PATH = 'latents/latent_mapping.csv'
TRAIN_CSV_PATH = 'data/splits/train.csv'
DIRECTIONS_DIR = 'editing_vectors'
OUTPUT_DIR = 'counterfactuals/images'
META_OUTPUT = 'counterfactuals/train_cf.csv'
STYLEGAN3_CKPT = 'pretrained/stylegan3-t-ffhq-1024x1024.pkl'
DEVICE = 'cuda'
TRUNCATION_PSI = 0.6

# ==== LOAD ====
latents = np.load(LATENTS_PATH)
mapping_df = pd.read_csv(MAPPING_PATH)
train_df = pd.read_csv(TRAIN_CSV_PATH)

def get_meta_for_latent_idx(latent_idx):
    train_idx = mapping_df.iloc[latent_idx]['train_csv_index']
    row = train_df.iloc[train_idx]
    return {
        'race': int(row['race_7c']),
        'gender': int(row['gender']),
        'age': int(row['age']),
        'file': row['file'],
        'latent_idx': latent_idx,
        'train_csv_index': train_idx
    }

# ==== LOAD STYLEGAN3 ====
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
stylegan3_path = os.path.join(project_root, 'stylegan3')
sys.path.append(stylegan3_path)
from stylegan3.legacy import load_network_pkl

def load_stylegan_generator(pkl_path, device):
    with open(pkl_path, 'rb') as f:
        G = load_network_pkl(f)['G_ema'].to(device)
    G.eval()
    return G

# ==== LOAD ALL DIRECTIONS ====
def load_directions(directions_dir):
    directions = {}
    for fn in os.listdir(directions_dir):
        if fn.endswith('.pt'):
            key = fn.replace('.pt','').replace('direction_','')
            directions[key] = torch.load(os.path.join(directions_dir, fn), map_location=DEVICE)
    print(f"[INFO] Loaded direction vectors: {list(directions.keys())}")
    return directions

# ==== CF DIRECTION PRIORITY PER IMAGE ====
def get_cf_directions_for_image(meta, directions):
    race_names = {0:"White", 1:"Black", 2:"Latino", 3:"EastAsian", 4:"SoutheastAsian", 5:"Indian", 6:"MiddleEastern"}
    original_race = meta['race']
    race_dir_candidates = [k for k in directions.keys() if "_to_" in k and race_names[original_race].replace("_", "") in k]
    # priority: race directions first, then gender, age
    return race_dir_candidates + [d for d in ['gender','age'] if d in directions]

# ==== APPLY DIRECTION ====
def apply_direction(w, direction, alpha=6.0):
    return w + alpha * direction.view(1, -1)

# ==== GENERATE 5 CFs PER IMAGE ====
def generate_cf_images(latents, selected_indices, decoder, directions, output_dir, meta_output):
    os.makedirs(output_dir, exist_ok=True)
    meta_records = []
    n_cf_per_img = 5
    for latent_idx in tqdm(selected_indices, desc='Generating 5 CFs/image'):
        meta = get_meta_for_latent_idx(latent_idx)
        w_latent = torch.tensor(latents[latent_idx], dtype=torch.float32, device=DEVICE)
        cf_directions = get_cf_directions_for_image(meta, directions)
        cf_types = []
        count_cf = 0
        used_directions = set()
        # generate prioritized CFs
        for dir_name in cf_directions:
            if count_cf >= n_cf_per_img:
                break
            if dir_name not in directions:
                continue
            w_cf = apply_direction(w_latent, directions[dir_name])
            img_cf = decoder.synthesis(w_cf.unsqueeze(0)).clamp(-1, 1)
            save_path = os.path.join(output_dir, f"{latent_idx:05d}_cf_{dir_name}.jpg")
            save_image((img_cf + 1) / 2, save_path)
            cf_types.append({
                'file': os.path.relpath(save_path, os.path.dirname(meta_output)),
                'cf_type': dir_name,
                'race': meta['race'],
                'gender': (1-meta['gender']) if dir_name == 'gender' else meta['gender'],
                'age': (meta['age']+15) if dir_name == 'age' else meta['age'],
                'is_cf': True,
                'latent_idx': latent_idx,
                'train_csv_index': meta['train_csv_index'],
                'orig_file': meta['file']
            })
            used_directions.add(dir_name)
            count_cf += 1
        # fill remaining CFs with other directions
        if count_cf < n_cf_per_img:
            remaining = [k for k in directions.keys() if k not in used_directions]
            for dir_name in remaining:
                if count_cf >= n_cf_per_img:
                    break
                w_cf = apply_direction(w_latent, directions[dir_name])
                img_cf = decoder.synthesis(w_cf.unsqueeze(0)).clamp(-1, 1)
                save_path = os.path.join(output_dir, f"{latent_idx:05d}_cf_{dir_name}.jpg")
                save_image((img_cf + 1) / 2, save_path)
                cf_types.append({
                    'file': os.path.relpath(save_path, os.path.dirname(meta_output)),
                    'cf_type': dir_name,
                    'race': meta['race'],
                    'gender': meta['gender'],
                    'age': meta['age'],
                    'is_cf': True,
                    'latent_idx': latent_idx,
                    'train_csv_index': meta['train_csv_index'],
                    'orig_file': meta['file']
                })
                count_cf += 1

        # original metadata
        meta_records.append({
            'file': meta['file'],
            'cf_type': 'original',
            'race': meta['race'],
            'gender': meta['gender'],
            'age': meta['age'],
            'is_cf': False,
            'latent_idx': latent_idx,
            'train_csv_index': meta['train_csv_index'],
            'orig_file': meta['file']
        })
        meta_records.extend(cf_types)

    # Save metadata
    meta_df = pd.DataFrame(meta_records)
    meta_df.to_csv(meta_output, index=False)
    print(f"[INFO] Saved CF metadata to {meta_output}")

# ==== MAIN ====
def main():
    # Load StyleGAN3 generator
    decoder = load_stylegan_generator(STYLEGAN3_CKPT, DEVICE)
    # Load directions
    directions = load_directions(DIRECTIONS_DIR)
    # Select all latents
    selected_indices = list(range(len(latents)))
    print(f"[INFO] Total images to generate: {len(selected_indices)}")
    # Generate CF images & metadata
    generate_cf_images(
        latents,
        selected_indices,
        decoder,
        directions,
        OUTPUT_DIR,
        META_OUTPUT
    )
    print("[DONE] All counterfactuals saved!")

if __name__ == '__main__':
    main()

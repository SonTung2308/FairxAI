import os
import json
import torch
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

from models.stylegan_wrapper import StyleGAN3Generator

# === HYPERPARAMETERS ===
CF_PER_IMAGE = 3           # Số ảnh phản thực mỗi ảnh gốc
EDITING_STRENGTH = 2.0     # Hệ số alpha cho latent manipulation
TARGET_ATTRIBUTES = ['race', 'gender', 'age']

# === Giả sử bạn có latent direction cho từng thuộc tính
DIRECTIONS = {
    'race': torch.load('editing_vectors/race.pt'),
    'gender': torch.load('editing_vectors/gender.pt'),
    'age': torch.load('editing_vectors/age.pt'),
}

# === Image transform để encode ảnh gốc (nếu cần)
to_tensor = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
])

def generate_cf_variants(stylegan: StyleGAN3Generator, z: torch.Tensor, base_img_name: str, out_dir: str):
    """Sinh nhiều ảnh phản thực từ một latent vector"""
    for attr in TARGET_ATTRIBUTES:
        for i in range(CF_PER_IMAGE):
            z_cf = stylegan.edit_latent(z, direction=DIRECTIONS[attr], alpha=EDITING_STRENGTH * (i+1))
            img_cf = stylegan.generate_images(z_cf.unsqueeze(0))[0]

            save_path = os.path.join(out_dir, f"{base_img_name}_{attr}_cf{i+1}.png")
            img_cf.save(save_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='Path to StyleGAN3 .pkl checkpoint')
    parser.add_argument('--out_dir', type=str, default='data/images_cf/')
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Khởi tạo generator
    stylegan = StyleGAN3Generator(checkpoint_path=args.ckpt, device='cuda')
    latents = stylegan.sample_latents(args.num_samples, seed=args.seed)

    print(f"[INFO] Generating counterfactual images into {args.out_dir}...")
    for i in tqdm(range(args.num_samples)):
        base_img_name = f"img{i:05d}"
        generate_cf_variants(stylegan, latents[i], base_img_name, args.out_dir)

    print("[DONE] All counterfactuals generated.")

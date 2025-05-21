import os
import torch
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

# === assume e4e encoder is already set up and in path ===
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from encoder4editing.models.psp import pSp   # e4e encoder class
from encoder4editing.utils.common import tensor2im

IMG_DIR = 'data/images/train'
CSV_PATH = 'data/splits/train.csv'
OUTPUT_LATENTS = 'latents/latents.npy'
OUTPUT_LABELS = 'latents/labels.npy'

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

@torch.no_grad()
def encode_images(encoder, df, device):
    latents = []
    labels = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_path = os.path.join('data/images/train', os.path.basename(row['file']))
        label = row['race_7c']

        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            _, codes = encoder(img_tensor, randomize_noise=False, return_latents=True)  # [1, 18, 512]
            latent_avg = encoder.latent_avg
            if latent_avg.ndim == 1:
                latent_avg = latent_avg.unsqueeze(0)
            latent_code = codes + latent_avg  # [1, 18, 512]
            latents.append(latent_code[:, 0, :].cpu().numpy())  # lấy layer đầu tiên (style vector)
            labels.append(label)
        except Exception as e:
            print(f"[WARN] Skipping {img_path}: {e}")

    return np.concatenate(latents, axis=0), np.array(labels)

if __name__ == '__main__':
    from argparse import Namespace

    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='Path to e4e encoder checkpoint (.pt)')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    os.makedirs('latents', exist_ok=True)

    device = torch.device(args.device)
    print(f"[INFO] Loading e4e encoder from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location=device)
    opts_dict = ckpt['opts']
    opts_dict['stylegan_weights'] = 'encoder4editing/pretrained_models/stylegan2.pt'
    opts_dict['checkpoint_path'] = args.ckpt
    opts_dict['device'] = args.device
    opts_dict['start_from_latent_avg'] = True
    opts = Namespace(**opts_dict)

    encoder = pSp(opts)
    encoder.load_state_dict(ckpt['state_dict'])
    encoder.eval().to(device)

    df = pd.read_csv(CSV_PATH)
    latents, labels = encode_images(encoder, df, device)
    np.save(OUTPUT_LATENTS, latents)
    np.save(OUTPUT_LABELS, labels)

    print(f"[DONE] Encoded {len(latents)} images → latents.npy and labels.npy")
import os
import urllib.request
import numpy as np
import torch

DIRECTION_URLS = {
    'gender': 'https://github.com/genforce/interfacegan/raw/master/boundaries/pggan_celebahq_gender_boundary.npy',
    'age': 'https://github.com/genforce/interfacegan/raw/master/boundaries/pggan_celebahq_age_boundary.npy'
}

SAVE_DIR = 'editing_vectors'
os.makedirs(SAVE_DIR, exist_ok=True)

def download_and_convert(name: str, url: str):
    npy_path = os.path.join(SAVE_DIR, f'{name}_boundary.npy')
    pt_path = os.path.join(SAVE_DIR, f'{name}.pt')

    print(f"[INFO] Downloading {name} direction from {url}")
    urllib.request.urlretrieve(url, npy_path)

    vec = np.load(npy_path)
    vec_torch = torch.tensor(vec, dtype=torch.float32)
    torch.save(vec_torch, pt_path)
    print(f"[OK] Saved {name}.pt to {pt_path}")

if __name__ == '__main__':
    for name, url in DIRECTION_URLS.items():
        download_and_convert(name, url)

    print("[DONE] All directions downloaded and converted.")

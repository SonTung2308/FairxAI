import os
import sys
import torch
import numpy as np
from typing import List, Union
from PIL import Image

# === STYLEGAN3 INIT ===
STYLEGAN3_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'stylegan3'))
if STYLEGAN3_PATH not in sys.path:
    sys.path.append(STYLEGAN3_PATH)

try:
    import dnnlib
    import legacy
except ImportError as e:
    raise ImportError("StyleGAN3 modules not found. Ensure stylegan3 is cloned and in sys.path") from e


class StyleGAN3Generator:
    """
    Wrapper cho mô hình StyleGAN3 để sinh ảnh phản thực (counterfactuals)
    """
    def __init__(self, checkpoint_path: str, device: Union[str, torch.device] = 'cuda'):
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self._load_generator()

    def _load_generator(self):
        print(f"[INFO] Loading StyleGAN3 generator from: {self.checkpoint_path}")
        with open(self.checkpoint_path, 'rb') as f:
            self.G = legacy.load_network_pkl(f)['G_ema'].to(self.device).eval()

    def generate_images(self, latent_codes: torch.Tensor, truncation_psi: float = 1.0) -> List[Image.Image]:
        """
        Sinh ảnh từ latent code
        Args:
            latent_codes: Tensor [N, 512] hoặc [N, z_dim] tuỳ theo config
            truncation_psi: hệ số truncation
        Returns:
            List các ảnh PIL.Image
        """
        imgs = []
        for z in latent_codes:
            z = z.unsqueeze(0).to(self.device)
            img = self.G(z, None, truncation_psi=truncation_psi, noise_mode='const')
            img = (img.clamp(-1, 1) + 1) * 127.5
            img = img.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)[0]
            imgs.append(Image.fromarray(img))
        return imgs

    def sample_latents(self, num_samples: int, seed: int = 0) -> torch.Tensor:
        """
        Sinh latent vectors z từ không gian chuẩn
        """
        torch.manual_seed(seed)
        return torch.randn(num_samples, self.G.z_dim, device=self.device)

    def edit_latent(self, z: torch.Tensor, direction: torch.Tensor, alpha: float) -> torch.Tensor:
        """
        Thay đổi latent theo hướng đã học (editing vector)
        """
        return z + alpha * direction.to(self.device)

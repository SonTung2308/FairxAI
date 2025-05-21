import os
import cv2
import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from models.resnet_backbone import ResNetBackbone
from models.classifier_head import MultiHeadClassifier
from xai.gradcam import GradCAM

# ==Config
image_paths = [
    "data/images/validation/sample1.jpg",
    "data/images/validation/sample2.jpg"
]
save_path = "results/plots/gradcam_compare.png"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==Transform
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# === Load Backbone
def load_backbone(path=None):
    model = ResNetBackbone("resnet50", pretrained=False).to(device)
    if path:
        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
    model.eval()
    return model

# === GradCAM Setup
def get_gradcam(model):
    target_layer = model.feature_extractor[-2][-1].conv2
    return GradCAM(model, target_layer)

# === Generate Grad-CAM image
def get_overlay(image_path, gradcam):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    heatmap = gradcam.generate(image_tensor)
    overlay = gradcam.overlay_heatmap(np.array(image), heatmap)
    return overlay

# === Load models
original_backbone = load_backbone("checkpoints/model.pth")  # Original backbone
debiased_backbone = load_backbone("checkpoints/debiased/debiased_backbone.pth")  # Debiased backbone

# === Prepare GradCAM handlers
gradcam_original = get_gradcam(original_backbone)
gradcam_debiased = get_gradcam(debiased_backbone)

# === Generate overlays for each image
original_imgs = [get_overlay(p, gradcam_original) for p in image_paths]
debiased_imgs = [get_overlay(p, gradcam_debiased) for p in image_paths]

# Plot and save
fig, axes = plt.subplots(2, 2, figsize=(10, 6))
titles = ["Original Model", "Debiased Model"]

for i in range(2):  # Rows: original vs debiased
    for j in range(2):  # Columns: sample1 vs sample2
        axes[i, j].imshow(original_imgs[j] if i == 0 else debiased_imgs[j])
        axes[i, j].axis("off")

# Add row titles
for ax, row_title in zip(axes[:, 0], titles):
    ax.set_ylabel(row_title, fontsize=14, labelpad=10, rotation=0, ha="right", va="center")

plt.tight_layout()
plt.savefig(save_path)
print(f"✅Saved comparison Grad-CAM to: {save_path}")
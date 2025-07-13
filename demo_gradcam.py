import os
import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import seaborn as sns

from train_baseline import BaselineResNet
from models.fairxai_resnet import FairXAIResNet
from xai.gradcam import GradCAM

# == Configuration ==
image_paths = [
    "data/images/validation/000000.jpg",
    "data/images/validation/000001.jpg",
    "data/images/validation/000002.jpg",
    "data/images/validation/000003.jpg",
]
baseline_ckpt = "checkpoints/baseline/baseline_final.pth"
debiased_ckpt = "checkpoints/debiased/final_model.pth"
save_path = "results/plots/gradcam_compare.png"

os.makedirs(os.path.dirname(save_path), exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# == Transform ==
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])

# == Model Loading ==
def load_baseline(path):
    model = BaselineResNet(model_name="resnet50", pretrained_backbone=False, num_classes=7).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def load_debiased(path):
    model = FairXAIResNet(num_classes=7, adv_dim=256, proj_dim=128, grl_lambda=0.1).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

# == Grad-CAM Setup ==
def get_gradcam(model):
    class LogitsWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            out = self.m(x)
            return out[0] if isinstance(out, tuple) else out

    wrapper = LogitsWrapper(model)
    target_layer = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module
    if target_layer is None:
        raise ValueError("No Conv2d layer found in model for GradCAM")
    return GradCAM(wrapper, target_layer)

# == Enhanced overlay function ==
def enhanced_overlay(path, gc, alpha=0.4):
    """Enhanced overlay with better heatmap visualization"""
    img = Image.open(path).convert("RGB")
    inp = transform(img).unsqueeze(0).to(device)
    heatmap = gc.generate(inp)
    
    # Normalize heatmap to [0, 1]
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    
    # Create colored heatmap using 'hot' colormap
    import matplotlib.cm as cm
    colored_heatmap = cm.hot(heatmap)[:, :, :3]  # Remove alpha channel
    
    # Resize to match original image
    img_array = np.array(img.resize((heatmap.shape[1], heatmap.shape[0])))
    
    # Create overlay
    overlay = alpha * colored_heatmap + (1 - alpha) * (img_array / 255.0)
    
    return img_array, heatmap, overlay

# Instantiate models
baseline_model = load_baseline(baseline_ckpt)
debiased_model = load_debiased(debiased_ckpt)

# Prepare Grad-CAM handlers
gc_baseline = get_gradcam(baseline_model)
gc_debiased = get_gradcam(debiased_model)

# == Generate data for visualization ==
baseline_data = []
debiased_data = []

for path in image_paths:
    # Baseline
    orig_img, heatmap, overlay = enhanced_overlay(path, gc_baseline)
    baseline_data.append((orig_img, heatmap, overlay))
    
    # Debiased
    orig_img, heatmap, overlay = enhanced_overlay(path, gc_debiased)
    debiased_data.append((orig_img, heatmap, overlay))

# == Professional Visualization ==
# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 11,
    'figure.titlesize': 16,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
})

# Create figure with custom grid layout
fig = plt.figure(figsize=(16, 10))
gs = GridSpec(3, len(image_paths) + 1, figure=fig, 
              width_ratios=[1] * len(image_paths) + [0.05],
              height_ratios=[1, 1, 0.8],
              hspace=0.15, wspace=0.05)

# Plot original images in top row
for i in range(len(image_paths)):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(baseline_data[i][0])
    ax.set_title(f'Sample {i+1}', fontweight='bold', pad=10)
    ax.axis('off')

# Plot baseline model results in second row
for i in range(len(image_paths)):
    ax = fig.add_subplot(gs[1, i])
    ax.imshow(baseline_data[i][2])
    ax.axis('off')
    
    # Add subtle border
    rect = patches.Rectangle((0, 0), baseline_data[i][2].shape[1]-1, 
                           baseline_data[i][2].shape[0]-1, 
                           linewidth=2, edgecolor='#2E86AB', facecolor='none')
    ax.add_patch(rect)

# Plot debiased model results in third row
for i in range(len(image_paths)):
    ax = fig.add_subplot(gs[2, i])
    ax.imshow(debiased_data[i][2])
    ax.axis('off')
    
    # Add subtle border
    rect = patches.Rectangle((0, 0), debiased_data[i][2].shape[1]-1, 
                           debiased_data[i][2].shape[0]-1, 
                           linewidth=2, edgecolor='#A23B72', facecolor='none')
    ax.add_patch(rect)

# Add row labels - properly aligned with each row
fig.text(0.02, 0.78, 'Original Images', rotation=90, fontsize=14, 
         fontweight='bold', ha='center', va='center')
fig.text(0.02, 0.56, 'Baseline Model\nGrad-CAM', rotation=90, fontsize=14, 
         fontweight='bold', ha='center', va='center', color='#2E86AB')
fig.text(0.02, 0.34, 'Debiased Model\nGrad-CAM', rotation=90, fontsize=14, 
         fontweight='bold', ha='center', va='center', color='#A23B72')

# Add colorbar for heatmap intensity
cbar_ax = fig.add_subplot(gs[:, -1])
sm = plt.cm.ScalarMappable(cmap='hot', norm=plt.Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar = plt.colorbar(sm, cax=cbar_ax)
cbar.set_label('Activation Intensity', rotation=270, labelpad=20, fontsize=12)
cbar.ax.tick_params(labelsize=10)

# Add main title
fig.suptitle('Grad-CAM Visualization: Baseline vs. Debiased Model Comparison', 
             fontsize=16, fontweight='bold', y=0.95)

# Add subtitle with technical details
fig.text(0.5, 0.02, 'Gradient-weighted Class Activation Mapping (Grad-CAM) highlights regions of highest importance for model predictions.\n' +
                    'Warmer colors (red/yellow) indicate higher activation, cooler colors (blue/black) indicate lower activation.',
         ha='center', va='bottom', fontsize=10, style='italic', color='#666666')

# Save with high quality
plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(save_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')

print(f"✅ Saved professional Grad-CAM visualization to: {save_path}")
print(f"✅ Also saved PDF version for publication")

# == Additional Analysis: Quantitative Metrics ==
def calculate_focus_metrics(heatmap, threshold=0.7):
    """Calculate focus concentration metrics"""
    high_activation = (heatmap > threshold).sum()
    total_pixels = heatmap.size
    concentration_ratio = high_activation / total_pixels
    
    # Calculate center of mass
    y_coords, x_coords = np.meshgrid(np.arange(heatmap.shape[1]), 
                                   np.arange(heatmap.shape[0]))
    total_mass = heatmap.sum()
    center_x = (x_coords * heatmap).sum() / total_mass
    center_y = (y_coords * heatmap).sum() / total_mass
    
    return {
        'concentration_ratio': concentration_ratio,
        'center_of_mass': (center_x, center_y),
        'max_activation': heatmap.max(),
        'mean_activation': heatmap.mean()
    }

# Calculate and print metrics
print("\n=== Quantitative Analysis ===")
for i, path in enumerate(image_paths):
    print(f"\nSample {i+1}:")
    baseline_metrics = calculate_focus_metrics(baseline_data[i][1])
    debiased_metrics = calculate_focus_metrics(debiased_data[i][1])
    
    print(f"  Baseline - Concentration: {baseline_metrics['concentration_ratio']:.3f}, "
          f"Max: {baseline_metrics['max_activation']:.3f}")
    print(f"  Debiased - Concentration: {debiased_metrics['concentration_ratio']:.3f}, "
          f"Max: {debiased_metrics['max_activation']:.3f}")
    
    concentration_diff = debiased_metrics['concentration_ratio'] - baseline_metrics['concentration_ratio']
    print(f"  Difference: {concentration_diff:+.3f} {'(More focused)' if concentration_diff > 0 else '(Less focused)'}")
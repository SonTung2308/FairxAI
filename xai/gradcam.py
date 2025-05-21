import torch
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


class GradCAM:
    """
    Simple Grad-CAM implementation for ResNet backbones.
    Works on last conv layer of ResNet (layer4[-1]).

    Args:
        model: full model (backbone only, NOT multi-head)
        target_layer: layer to compute Grad-CAM on (usually last conv)
    """
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
        
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.hook_handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(self.target_layer.register_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

    def generate(self, input_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: input image tensor [1, 3, H, W]
            class_idx: index of the class to explain (e.g. race class 2)
        Returns:
            heatmap: [H, W] numpy array normalized to 0-1
        """
        output = self.model(input_tensor)  # [1, C]
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        self.model.zero_grad()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1).squeeze()  # [H, W]
        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= cam.max()
        return cam.cpu().numpy()

    @staticmethod
    def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha=0.4):
        """
        Overlay CAM on original image.

        Args:
            image: original image [H, W, 3]
            heatmap: CAM heatmap [H, W]
        Returns:
            overlayed image [H, W, 3]
        """
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
        return overlayed

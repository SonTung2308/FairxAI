import torch
import torch.nn as nn
import torchvision.models as models


class ResNetBackbone(nn.Module):
    """
    Feature extractor using torchvision pretrained ResNet models.
    Supports ResNet-34, ResNet-50, ResNet-152.
    
    Args:
        model_name (str): 'resnet34', 'resnet50', 'resnet152'
        pretrained (bool): Load ImageNet pretrained weights
        output_dim (int): Output feature size (default: 2048 for resnet50/152, 512 for resnet34)
    """
    def __init__(self, model_name="resnet50", pretrained=True):
        super().__init__()

        # Load ResNet backbone from torchvision
        if model_name == "resnet34":
            resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.output_dim = 512
        elif model_name == "resnet50":
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            self.output_dim = 2048
        elif model_name == "resnet152":
            resnet = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1 if pretrained else None)
            self.output_dim = 2048
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        # Remove the final classification layer (fc)
        modules = list(resnet.children())[:-1]  # remove fc layer
        self.feature_extractor = nn.Sequential(*modules)

    def forward(self, x):
        """
        Args:
            x (Tensor): Input tensor [B, 3, H, W]
        Returns:
            Tensor: Feature vector [B, output_dim]
        """
        x = self.feature_extractor(x)         # Output: [B, C, 1, 1]
        x = x.view(x.size(0), -1)             # Flatten to [B, output_dim]
        return x

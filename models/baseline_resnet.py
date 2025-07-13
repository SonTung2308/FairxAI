import torch.nn as nn
from models.resnet_backbone import ResNetBackbone

class BaselineResNet(nn.Module):
    """
    Baseline ResNet classifier on FairFace (race_7c):
      - backbone: ResNetBackbone(model_name, pretrained)
      - classifier: Dropout(0.5) + Linear(feat_dim, num_classes)
    """

    def __init__(self,
                 model_name: str = "resnet50",
                 pretrained_backbone: bool = True,
                 num_classes: int = 7):
        super().__init__()
        # ResNetBackbone sẽ export features đầu ra kích thước feat_dim
        self.backbone = ResNetBackbone(model_name=model_name,
                                       pretrained=pretrained_backbone)
        self.feat_dim = self.backbone.output_dim
        # classifier head giống hệt train_baseline.py
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.feat_dim, num_classes)
        )

    def forward(self, x):
        """
        Args:
            x: Tensor hình (B,3,H,W)
        Returns:
            logits: Tensor (B, num_classes)
        """
        feat = self.backbone(x)            # [B, feat_dim]
        logits = self.classifier(feat)     # [B, num_classes]
        return logits
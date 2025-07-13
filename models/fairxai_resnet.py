import torch.nn as nn
import torch
from torchvision import models
from utils.training_utils import GRL

class FairXAIResNet(nn.Module):
    def __init__(self,num_classes=7,adv_dim=256,proj_dim=128,grl_lambda=1.0):
        super().__init__()
        backbone=models.resnet50(weights="IMAGENET1K_V1")
        self.backbone=nn.Sequential(*list(backbone.children())[:-1])
        self.feat_dim=2048
        self.classifier=nn.Sequential(nn.Dropout(0.5),nn.Linear(self.feat_dim,num_classes))
        self.grl=GRL(grl_lambda)
        self.adv=nn.Sequential(
            nn.Linear(self.feat_dim,adv_dim),
            nn.BatchNorm1d(adv_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(adv_dim,num_classes)
        )
        self.projector=nn.Sequential(
            nn.Linear(self.feat_dim,proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim,proj_dim)
        )
    def forward(self,x):
        feats=self.backbone(x).view(x.size(0),-1)
        cls_logits=self.classifier(feats)
        adv_feats=self.grl(feats);adv_logits=self.adv(adv_feats)
        proj=self.projector(feats)
        return cls_logits,adv_logits,proj,feats

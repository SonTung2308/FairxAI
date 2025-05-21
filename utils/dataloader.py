import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class FairFaceDataset(Dataset):
    """
    Custom Dataset for FairFace with optional single-task classification (race_7c, gender, age).
    """
    def __init__(self, csv_file, transform=None, label_maps=None, label_type="race_7c"):
        """
        Args:
            csv_file (str): Path to CSV file.
            transform (albumentations.Compose)
            label_maps (dict): Dictionary of mappings for each target label.
            label_type (str): One of 'race_7c', 'gender', 'age'
        """
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.label_maps = label_maps or {}
        self.label_type = label_type

        # Validate: label_type must be in label_maps
        if self.label_type not in self.label_maps:
            raise ValueError(f"[ERROR] label_type '{self.label_type}' not found in label_maps")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join("data", row["file"])
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"[ERROR] Cannot read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        # Safe label encoding with error report
        raw_label = row[self.label_type]
        try:
            label = self.label_maps[self.label_type][raw_label]
        except KeyError:
            raise KeyError(f"[ERROR] Label '{raw_label}' not found in label_maps['{self.label_type}'] at index {idx}")

        return image, torch.tensor(label)

def get_transforms(img_size=224, train=True):
    if train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
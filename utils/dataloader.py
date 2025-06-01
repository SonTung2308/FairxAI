import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import defaultdict
import numpy as np

def _safe_label(label, label_map):
    # Robust mapping: auto-convert giữa int <-> str (nếu không thấy key)
    if label in label_map:
        return label_map[label]
    try:
        return label_map[int(label)]
    except (KeyError, ValueError, TypeError):
        try:
            return label_map[str(label)]
        except (KeyError, ValueError, TypeError):
            raise KeyError(f"[ERROR] Label '{label}' not found in mapping keys {list(label_map.keys())}")

class FairFaceDataset(Dataset):
    """
    Custom Dataset for FairFace with single-task classification (race_7c, gender, age).
    """
    def __init__(self, csv_file, transform=None, label_maps=None, label_type="race_7c", img_root="data"):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.label_maps = label_maps or {}
        self.label_type = label_type
        self.img_root = img_root

        # Validate: label_type must be in label_maps
        if self.label_type not in self.label_maps:
            raise ValueError(f"[ERROR] label_type '{self.label_type}' not found in label_maps")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join(self.img_root, os.path.basename(row["file"]))
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"[ERROR] Cannot read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]

        raw_label = row[self.label_type]
        label = _safe_label(raw_label, self.label_maps[self.label_type])
        # Đảm bảo group order: [race_7c, gender, age_group]
        group_race_7c = _safe_label(row['race_7c'], self.label_maps['race_7c'])
        group_gender = _safe_label(row['gender'], self.label_maps['gender'])
        # Với age_group: nếu file CSV có cột age_group, dùng luôn; nếu không, convert từ age
        # Ví dụ:
        # group_age = _safe_label(row['age_group'], self.label_maps['age_group'])
        # Nếu chỉ có số tuổi, phải mapping sang group
        group_age = 0
        if 'age_group' in self.df.columns:
            group_age = _safe_label(row['age_group'], self.label_maps['age_group'])
        else:
            # Chuyển số sang group
            age_map = [(0,2),(3,9),(10,19),(20,29),(30,39),(40,49),(50,59),(60,69),(70,200)]
            age_label = int(row['age'])
            for i, (low, high) in enumerate(age_map):
                if low <= age_label <= high:
                    group_age = i
                    break
        # Trả về mảng group đủ 3 attribute!
        group_attrs = np.array([group_race_7c, group_gender, group_age], dtype=np.int64)

        return image, torch.tensor(label), group_attrs

class CFPairDataset(Dataset):
    """
    Flattened dataset: mỗi sample là 1 cặp (original, 1 counterfactual), duyệt hết mọi CF cho mỗi subject.
    """
    def __init__(self, csv_file, transform=None, label_maps=None, label_type="race_7c", img_root="data"):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.label_maps = label_maps or {}
        self.label_type = label_type
        self.img_root = img_root

        # Build all (orig, cf) pairs
        self.pairs = []
        subjects = defaultdict(lambda: {"orig": None, "cf": []})
        for idx, row in self.df.iterrows():
            sid = row["subject_id"]
            if not row["is_cf"]:
                subjects[sid]["orig"] = idx
            else:
                subjects[sid]["cf"].append(idx)
        for sid, info in subjects.items():
            orig_idx = info["orig"]
            for cf_idx in info["cf"]:
                self.pairs.append((orig_idx, cf_idx))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        orig_idx, cf_idx = self.pairs[idx]
        row_orig = self.df.iloc[orig_idx]
        row_cf = self.df.iloc[cf_idx]
        orig_path = os.path.join(self.img_root, os.path.basename(row_orig["file"]))
        cf_path   = os.path.join(self.img_root, os.path.basename(row_cf["file"]))
        orig_img = cv2.imread(orig_path)
        cf_img = cv2.imread(cf_path)
        if orig_img is None or cf_img is None:
            raise FileNotFoundError(f"[ERROR] Cannot read image: {orig_path if orig_img is None else cf_path}")
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        cf_img = cv2.cvtColor(cf_img, cv2.COLOR_BGR2RGB)
        if self.transform:
            orig_img = self.transform(image=orig_img)["image"]
            cf_img = self.transform(image=cf_img)["image"]
        y_orig = self.label_maps[self.label_type][row_orig[self.label_type]]
        y_cf = self.label_maps[self.label_type][row_cf[self.label_type]]
        demo_orig = self.label_maps['race_7c'][row_orig['race_7c']]
        demo_cf = self.label_maps['race_7c'][row_cf['race_7c']]
        return orig_img, torch.tensor(y_orig), torch.tensor(demo_orig), cf_img, torch.tensor(y_cf), torch.tensor(demo_cf)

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
    
def get_fairface_loader(csv_file, label_maps, label_type, img_root="data", batch_size=64, shuffle=True, num_workers=4, train=True):
    dataset = FairFaceDataset(csv_file, transform=get_transforms(train=train), label_maps=label_maps, label_type=label_type, img_root=img_root)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)
    return loader

def get_cf_pair_loader(csv_file, label_maps, label_type, img_root="data", batch_size=32, shuffle=True, num_workers=4, train=True):
    dataset = CFPairDataset(csv_file, transform=get_transforms(train=train), label_maps=label_maps, label_type=label_type, img_root=img_root)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)
    return loader

LABEL_MAPS = {
    "race_7c": {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6},
    "gender": {0:0, 1:1},
    "age_group": {"0-2":0, "3-9":1, "10-19":2, "20-29":3, "30-39":4, "40-49":5, "50-59":6, "60-69":7, "70+":8}
}

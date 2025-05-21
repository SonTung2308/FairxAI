# FairxAI

This repository provides tools for benchmarking and debiasing facial attribute models using the FairFace dataset. Follow the instructions below to set up the environment and run the necessary scripts.

---

## **1. Setup Instructions**

### **1.1 Clone Required Repositories**

```bash
git clone https://github.com/MQuang2512/FairxAI.git
cd FairxAI

# Clone submodules
git clone https://github.com/omertov/encoder4editing.git
git clone https://github.com/NVlabs/stylegan3.git
```

---

### **1.2 Download Pretrained Models**

Download the following pretrained models and place them in the `pretrained/` directory:

* `e4e_ffhq_encode.pt`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1) 
* `model_ir_se50.pth`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1)
* `stylegan2_ffhq.pth`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1)
* `stylegan2.pth`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1)

> Ensure `model_ir_se50.pth`, `stylegan2_ffhq.pth`, `stylegan2.pth` being placed in `encoder4editing/pretrained_models`
> `e4e_ffhq_encode.pt` is placed in `pretrained/`

---

### **1.3 Create Conda Environment**

```bash
conda create -n fairx python=3.11 -y
conda activate fairx
pip install -r requirements.txt
```

---

### **1.4 Download FairFace Dataset (Subset)**

```bash
python scripts/download_fairface.py
```

This script will download the FairFace images and generate:

* `data/splits/train.csv`
* `data/splits/validation.csv`

---

### **1.5 Evaluate the Baseline Model**

```bash
python eval.py
```

This will benchmark the original pretrained model on FairFace using the `race_7c` attribute.

---

### **1.6 Download latents vector for gender, age**
Download the following pretrained models and place them in the `editing_vectors/` directory:

* `age.pt`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1) 
* `gender.pth`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1)

### **1.7 Encode Latent Representations**

```bash
python scripts/encode_latents.py
```

This encodes each image in `data/images/train` using the `e4e` encoder and saves the latent vectors for downstream tasks.

---

## **2. Folder Structure**

```
FairxAI/
├── encoder4editing/          # Cloned repo for e4e
├── stylegan3/                # Cloned repo for StyleGAN3
├── pretrained/               # Place pretrained .pt/.pkl files here
├── data/
│   ├── images/               # Contains train and validation images
│   └── splits/               # CSV files with train/validation splits
├── scripts/
│   ├── download_fairface.py  # Script to download FairFace dataset
│   └── encode_latents.py     # Latent encoding script using e4e
├── eval.py                   # Benchmarking script
├── requirements.txt
└── README.md
...
```

---

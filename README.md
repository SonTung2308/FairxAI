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
* `gender.pt`: [Download link](https://drive.google.com/drive/u/0/folders/1vEsX_B2C0JnF3bq0QTSYAds1pqEDE6C1)

### **1.7 Encode Latent Representations**

```bash
python scripts/encode_latents.py
```

This encodes each image in `data/images/train` using the `e4e` encoder and saves the latent vectors for downstream tasks.

---

### **1.7.1 Plan Counterfactual Distribution**

Before generating counterfactual images, you need to create a distribution plan that specifies how many counterfactuals should be generated for each group (e.g., race, gender, age) to achieve a balanced dataset. This plan is saved as a JSON file and is used in the next step.

You can generate a sample planning file using a script (replace with your actual script name if different):

```bash
python scripts/plan_cf_distribution.py --input_csv data/splits/train.csv --output_json results/cf_planning/cf_generation_plan.json
```

- The planning script analyzes the current dataset and outputs a JSON file specifying the number of counterfactuals needed per group.
- This file is required as input for the counterfactual generation step (`--cf_planning_file`).
- Adjust the script and parameters as needed to match your fairness or balancing criteria.

---

### **1.8 Generate Counterfactuals Based on Distribution**

Generate counterfactual images for each subject to balance the dataset across sensitive attributes (race, gender, age) according to a specified distribution plan. This step uses the latent vectors and pretrained direction vectors to create counterfactuals that help mitigate bias.

```bash
python scripts/generate_cf_images.py --latent_path latents/improved_latents.npy --label_path latents/improved_labels.npy --directions_dir editing_vectors --output_dir counterfactuals/ --data_dir data --cf_planning_file results/cf_planning/cf_generation_plan.json --device cuda --decoder_ckpt pretrained/stylegan3-t-ffhq-1024x1024.pkl
```

- This script generates counterfactual images for each original image, modifying race, gender, and age attributes based on the distribution specified in the planning file.
- The generated images and their metadata are saved in the `counterfactuals/` directory.
- The process ensures the number of counterfactuals per group matches the desired distribution for fair benchmarking and debiasing.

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

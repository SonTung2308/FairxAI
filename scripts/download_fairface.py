import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image

# === Configuration ===
IMG_SIZE = (224, 224)
OUTPUT_DIR = "data"
IMG_DIR = os.path.join(OUTPUT_DIR, "images")
CSV_DIR = os.path.join(OUTPUT_DIR, "splits")

# === Ensure folders exist ===
os.makedirs(os.path.join(IMG_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(IMG_DIR, "validation"), exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

# === Download dataset ===
print("📥 Downloading FairFace from Hugging Face...")
dataset = load_dataset("HuggingFaceM4/FairFace", "0.25", trust_remote_code=True)

# === Process splits ===
for split in ["train", "validation"]:
    print(f"\n🔄 Processing split: {split}")
    records = []
    split_dir = os.path.join(IMG_DIR, split)
    os.makedirs(split_dir, exist_ok=True)

    for i, example in tqdm(enumerate(dataset[split]), total=len(dataset[split])):
        try:
            # Convert and resize
            image: Image.Image = example["image"]
            image = image.convert("RGB").resize(IMG_SIZE)

            # Save image
            img_name = f"{i:06d}.jpg"
            img_path = os.path.join(split_dir, img_name)
            image.save(img_path)

            # Save metadata
            records.append({
                "file": os.path.relpath(img_path, OUTPUT_DIR),
                "age": example.get("age"),
                "gender": example.get("gender"),
                "race_4c": example.get("race_4"),
                "race_7c": example.get("race")
            })

        except Exception as e:
            print(f"[!] Error at index {i}: {e}")

    # Save CSV
    df = pd.DataFrame(records)
    csv_path = os.path.join(CSV_DIR, f"{split}.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved {split} metadata to {csv_path}")

import os
import pandas as pd

def main():
    # Đường dẫn thư mục chứa ảnh và metadata (đổi nếu cần)
    cf_dir = 'counterfactuals'
    cf_csv = os.path.join(cf_dir, 'train_cf.csv')
    out_csv = os.path.join(cf_dir, 'test_cf.csv')

    # Đọc metadata đã được generate từ bước trước (generate_cf_images.py)
    if not os.path.exists(cf_csv):
        print(f"Metadata file {cf_csv} not found!")
        return

    df = pd.read_csv(cf_csv)
    print(f"[INFO] Loaded {len(df)} records from {cf_csv}")

    # Chuẩn hóa/trích chọn các cột cần thiết (nếu cần)
    keep_columns = [
        'file', 'subject_id', 'race', 'gender', 'age', 
        'is_cf', 'cf_type', 'cf_strength', 'race_name', 'gender_name'
    ]
    if not all(col in df.columns for col in keep_columns):
        print("[ERROR] Missing required columns in metadata. Please check input!")
        return
    df_out = df[keep_columns]

    # Ghi ra file CSV mới cho test
    df_out.to_csv(out_csv, index=False)
    print(f"[SUCCESS] Saved metadata to {out_csv}")
    print(df_out.head())

    # (Optional) Thống kê nhanh
    print("\n--- Distribution by race (after augmentation) ---")
    print(df_out['race_name'].value_counts())
    print("\n--- Distribution by cf_type ---")
    print(df_out['cf_type'].value_counts())

if __name__ == '__main__':
    main()

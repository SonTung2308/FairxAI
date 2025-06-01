import os
import shutil
import pandas as pd

# Mapping cho race/gender như FairFace 7c
race_7c_map = {
    0: 'White',
    1: 'Black',
    2: 'East Asian',
    3: 'Southeast Asian',
    4: 'Indian',
    5: 'Middle Eastern',
    6: 'Latino_Hispanic'
}
gender_map = {0: 'Male', 1: 'Female'}
age_group_map = {
    0: '0-2',
    1: '3-9',
    2: '10-19',
    3: '20-29',
    4: '30-39',
    5: '40-49',
    6: '50-59',
    7: '60-69',
    8: '70+'
}

def safe_int(val, default=-1):
    try:
        return int(val)
    except:
        return default

def main():
    train_csv = 'data/splits/train.csv'
    cf_csv = 'counterfactuals/train_cf.csv'
    cf_img_dir = 'counterfactuals/images'
    img_dir = 'data/images/train'
    out_csv = 'data/splits/train_augmented.csv'

    # Đọc dữ liệu
    df_goc = pd.read_csv(train_csv)
    df_cf = pd.read_csv(cf_csv)

    # 1. Giữ nguyên tên file CF đã sinh
    df_goc['file'] = df_goc['file'].apply(lambda x: f'images/{os.path.basename(str(x))}')
    df_cf['file'] = df_cf['file'].apply(lambda x: f'images/{os.path.basename(str(x))}')

    # 2. Copy ảnh CF vào data/images/train với đúng tên
    os.makedirs(img_dir, exist_ok=True)
    cf_files = df_cf['file'].unique()
    for file_rel in cf_files:
        fname = os.path.basename(file_rel)
        src = os.path.join(cf_img_dir, fname)
        dst = os.path.join(img_dir, fname)
        if not os.path.exists(dst):
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"[WARNING] Không tìm thấy file CF: {src}")
    print(f"✅ Đã copy {len(cf_files)} ảnh CF sang {img_dir}")

    # 3. CHUẨN HÓA metadata GỐC
    if 'race' not in df_goc.columns:
        df_goc['race'] = df_goc['race_7c']
    if 'gender' not in df_goc.columns:
        df_goc['gender'] = -1
    if 'age' not in df_goc.columns:
        df_goc['age'] = -1
    df_goc['race'] = df_goc['race'].apply(safe_int)
    df_goc['gender'] = df_goc['gender'].apply(safe_int)
    df_goc['age'] = df_goc['age'].apply(safe_int)

    def extract_subject_id(filename):
        base = os.path.basename(filename)
        subj = base.split('_')[0].split('.')[0]
        return subj
    df_goc['subject_id'] = df_goc['file'].apply(extract_subject_id)
    df_cf['subject_id'] = df_cf['file'].apply(extract_subject_id)
    df_goc['is_cf'] = False
    df_goc['cf_type'] = ''
    df_goc['cf_strength'] = ''
    df_goc['race_name'] = df_goc['race'].map(race_7c_map).fillna('Unknown')
    df_goc['gender_name'] = df_goc['gender'].map(gender_map).fillna('Unknown')
    # Đảm bảo age_group là CHUỖI (không bao giờ là số)
    df_goc['age_group'] = df_goc['age'].map(age_group_map).fillna('Unknown').astype(str)

    # 4. CHUẨN HÓA metadata COUNTERFACTUAL
    for col in ['subject_id', 'is_cf', 'cf_type', 'cf_strength', 'race', 'gender', 'age']:
        if col not in df_cf.columns:
            if col == 'is_cf':
                df_cf[col] = True
            elif col in ['race', 'gender', 'age']:
                df_cf[col] = -1
            else:
                df_cf[col] = ''
    for col in ['subject_id', 'cf_type', 'cf_strength']:
        df_cf[col] = df_cf[col].fillna('').astype(str)
    df_cf['race'] = df_cf['race'].apply(safe_int)
    df_cf['gender'] = df_cf['gender'].apply(safe_int)
    df_cf['age'] = df_cf['age'].apply(safe_int)
    df_cf['race_name'] = df_cf['race'].map(race_7c_map).fillna('Unknown')
    df_cf['gender_name'] = df_cf['gender'].map(gender_map).fillna('Unknown')
    # Đảm bảo age_group là CHUỖI, không phải số
    df_cf['age_group'] = df_cf['age'].map(age_group_map).fillna('Unknown').astype(str)

    # Target = race (single task)
    df_goc['target'] = df_goc['race']
    df_cf['target'] = df_cf['race']

    # Cột cần giữ
    keep_columns = [
        'file', 'subject_id', 'race', 'gender', 'age', 'age_group', 'is_cf',
        'cf_type', 'cf_strength', 'race_name', 'gender_name', 'target'
    ]
    df_goc = df_goc[keep_columns]
    df_cf = df_cf[keep_columns]

    # 5. Gộp lại, fill toàn bộ NaN nếu còn
    df_all = pd.concat([df_goc, df_cf], ignore_index=True)
    for col in df_all.columns:
        if df_all[col].dtype == object:
            df_all[col] = df_all[col].fillna('')
        else:
            df_all[col] = df_all[col].fillna(-1)

    print(f"[INFO] Tổng số mẫu: {len(df_all)}")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_all.to_csv(out_csv, index=False)
    print(f"[SUCCESS] Đã lưu metadata huấn luyện MULTI-TASK AN TOÀN tại: {out_csv}")

    # 6. XÓA HẾT ẢNH trong counterfactuals/images/
    deleted_count = 0
    for fname in os.listdir(cf_img_dir):
        file_path = os.path.join(cf_img_dir, fname)
        try:
            if os.path.isfile(file_path):
                os.remove(file_path)
                deleted_count += 1
        except Exception as e:
            print(f"[WARNING] Không xóa được {file_path}: {e}")
    print(f"🗑️  Đã xóa {deleted_count} ảnh counterfactuals khỏi {cf_img_dir}")

    # Thống kê nhanh
    print("\n--- Distribution by race (after augmentation) ---")
    print(df_all['race_name'].value_counts())
    print("\n--- Distribution by gender ---")
    print(df_all['gender_name'].value_counts())
    print("\n--- Distribution by age group ---")
    print(df_all['age_group'].value_counts())
    print("\n--- Distribution by is_cf ---")
    print(df_all['is_cf'].value_counts())

if __name__ == '__main__':
    main()

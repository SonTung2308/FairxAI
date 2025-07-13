import os
import shutil
import pandas as pd
from tqdm import tqdm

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

def transfer_and_cleanup_images(cf_files, cf_img_dir, img_dir):
    """
    Chuyển từng ảnh từ thư mục CF sang thư mục train và xóa ngay lập tức
    """
    os.makedirs(img_dir, exist_ok=True)
    
    transferred_count = 0
    deleted_count = 0
    warning_count = 0
    
    print(f"🔄 Bắt đầu chuyển {len(cf_files)} ảnh counterfactual...")
    
    # Sử dụng tqdm để hiển thị progress bar
    for file_rel in tqdm(cf_files, desc="Transferring images", unit="file"):
        fname = os.path.basename(file_rel)
        src = os.path.join(cf_img_dir, fname)
        dst = os.path.join(img_dir, fname)
        
        # Kiểm tra file đích đã tồn tại chưa
        if os.path.exists(dst):
            # Nếu file đích đã tồn tại, chỉ cần xóa file nguồn
            try:
                if os.path.exists(src):
                    os.remove(src)
                    deleted_count += 1
            except Exception as e:
                print(f"\n[WARNING] Không xóa được {src}: {e}")
                warning_count += 1
            continue
        
        # Copy file
        if os.path.exists(src):
            try:
                # Copy file sang thư mục đích
                shutil.copy2(src, dst)
                transferred_count += 1
                
                # Xóa file nguồn ngay lập tức
                os.remove(src)
                deleted_count += 1
                
            except Exception as e:
                print(f"\n[WARNING] Lỗi khi xử lý {fname}: {e}")
                warning_count += 1
        else:
            print(f"\n[WARNING] Không tìm thấy file CF: {src}")
            warning_count += 1
    
    print(f"\n✅ Hoàn thành!")
    print(f"   📁 Đã chuyển: {transferred_count} ảnh")
    print(f"   🗑️  Đã xóa: {deleted_count} ảnh")
    if warning_count > 0:
        print(f"   ⚠️  Cảnh báo: {warning_count} file")
    
    return transferred_count, deleted_count, warning_count

def main():
    train_csv = 'data/splits/train.csv'
    cf_csv = 'counterfactuals/train_cf.csv'
    cf_img_dir = 'counterfactuals/images'
    img_dir = 'data/images/train'
    out_csv = 'data/splits/train_augmented.csv'

    # Đọc dữ liệu
    print("📖 Đang đọc dữ liệu...")
    df_goc = pd.read_csv(train_csv)
    df_cf = pd.read_csv(cf_csv)

    # 1. Giữ nguyên tên file CF đã sinh
    df_goc['file'] = df_goc['file'].apply(lambda x: f'images/{os.path.basename(str(x))}')
    df_cf['file'] = df_cf['file'].apply(lambda x: f'images/{os.path.basename(str(x))}')

    # 2. Chuyển và xóa ảnh CF với progress bar
    cf_files = df_cf['file'].unique()
    transferred, deleted, warnings = transfer_and_cleanup_images(cf_files, cf_img_dir, img_dir)

    # 3. CHUẨN HÓA metadata GỐC
    print("🔧 Đang chuẩn hóa metadata gốc...")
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
    print("🔧 Đang chuẩn hóa metadata counterfactual...")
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
    print("📊 Đang gộp dữ liệu...")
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

    # 6. Kiểm tra và dọn dẹp thư mục CF (nếu còn file nào sót lại)
    print("🧹 Đang kiểm tra và dọn dẹp thư mục counterfactuals...")
    remaining_files = []
    if os.path.exists(cf_img_dir):
        remaining_files = [f for f in os.listdir(cf_img_dir) if os.path.isfile(os.path.join(cf_img_dir, f))]
    
    if remaining_files:
        print(f"⚠️  Phát hiện {len(remaining_files)} file còn sót lại, đang xóa...")
        for fname in tqdm(remaining_files, desc="Cleaning up", unit="file"):
            file_path = os.path.join(cf_img_dir, fname)
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"\n[WARNING] Không xóa được {file_path}: {e}")
        print("✅ Hoàn tất dọn dẹp!")
    else:
        print("✅ Thư mục counterfactuals đã sạch!")

    # Thống kê nhanh
    print("\n" + "="*50)
    print("📈 THỐNG KÊ CUỐI CÙNG")
    print("="*50)
    print(f"📁 Tổng số mẫu: {len(df_all)}")
    print(f"🔄 Đã chuyển: {transferred} ảnh")
    print(f"🗑️  Đã xóa: {deleted} ảnh")
    
    print("\n--- Phân bố theo chủng tộc (sau augmentation) ---")
    print(df_all['race_name'].value_counts())
    print("\n--- Phân bố theo giới tính ---")
    print(df_all['gender_name'].value_counts())
    print("\n--- Phân bố theo nhóm tuổi ---")
    print(df_all['age_group'].value_counts())
    print("\n--- Phân bố theo loại dữ liệu ---")
    print(df_all['is_cf'].value_counts())

if __name__ == '__main__':
    main()
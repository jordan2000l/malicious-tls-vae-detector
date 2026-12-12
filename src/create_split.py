# -*- coding: utf-8 -*-
"""
神聖切分 (The Sacred Split) 腳本
目的：
1. 讀取完整的 'certificates_complete_features.csv'。
2. 將其 80/20 分割為訓練集 (Train) 和測試集 (Test)。
3. 將分割後的 CSV 儲存為 'global_train_data.csv' 和 'global_test_data.csv'。
4. 根據這兩份 CSV 名單，將 'all_benign_images' 和 'all_malicious_images' 
   中的「圖片」複製到新的 'Global_Train_Set_Images' 和 'Global_Test_Set_Images' 資料夾。

這一步是為了確保 VAE 和 HistGB 在「完全相同」且「無污染」的資料集上進行訓練和測試。
"""
import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm # 用來顯示進度條，如果沒有請 pip install tqdm

# ===================================================================
# 1. ★★★ 參數設定 (請檢查這些路徑！) ★★★
# ===================================================================

# --- 1. 您的「來源」資料 (您已有的) ---
# 指向您「完整」的 CSV 檔案 (79 特徵版)
SOURCE_CSV_PATH = 'certificates_complete_features.csv'

# 指向您「完整」的圖片資料夾 (來自 combined_data)
SOURCE_BENIGN_IMG_DIR = os.path.join('combined_data', 'all_benign_images')
SOURCE_MALICIOUS_IMG_DIR = os.path.join('combined_data', 'all_malicious_images')

# --- 2. 您的「輸出」資料夾 (腳本會自動建立) ---
# 這是我們新的、乾淨的 80% 訓練集圖片資料夾
TRAIN_DIR_IMG = 'Global_Train_Set_Images'
# 這是我們新的、神聖的 20% 測試集 (考卷A) 圖片資料夾
TEST_DIR_IMG = 'Global_Test_Set_Images'

# 這是我們新的 80% 訓練集 CSV
TRAIN_CSV_PATH = 'global_train_data.csv'
# 這是我們新的 20% 測試集 CSV
TEST_CSV_PATH = 'global_test_data.csv'

# --- 3. 切分參數 ---
TEST_SET_SIZE = 0.2 # 20% 作為測試集
RANDOM_STATE_SEED = 42 # 神聖的種子碼，確保每次切分都一樣

# ===================================================================
# 2. 輔助函數
# ===================================================================

def copy_files(file_list_df, source_benign_dir, source_malicious_dir, dest_dir):
    """
    根據 DataFrame 中的檔名和標籤，將圖片從來源複製到目的地。
    """
    dest_benign = os.path.join(dest_dir, 'benign')
    dest_malicious = os.path.join(dest_dir, 'malicious')
    
    # 建立目標資料夾
    os.makedirs(dest_benign, exist_ok=True)
    os.makedirs(dest_malicious, exist_ok=True)
    
    print(f"\n正在複製檔案至 {dest_dir}...")
    
    # 使用 .iterrows() 遍歷 DataFrame
    for _, row in tqdm(file_list_df.iterrows(), total=len(file_list_df)):
        try:
            filename_pem = row['filename']
            # ★★★ 關鍵：您的 CSV 檔名是 .pem，但圖片檔是 .png
            filename_png = filename_pem.replace('.pem', '.png')
            label = row['label']
            
            if label == 0:
                # 這是良性樣本
                source_path = os.path.join(source_benign_dir, filename_png)
                dest_path = os.path.join(dest_benign, filename_png)
            else:
                # 這是惡性樣本
                source_path = os.path.join(source_malicious_dir, filename_png)
                dest_path = os.path.join(dest_malicious, filename_png)
                
            # 檢查來源檔案是否存在
            if os.path.exists(source_path):
                shutil.copy(source_path, dest_path)
            else:
                print(f"  [警告] 找不到來源圖片: {source_path}")
                
        except Exception as e:
            print(f"  [錯誤] 複製檔案 {filename_png} 時失敗: {e}")

# ===================================================================
# 3. 主程式
# ===================================================================

def main():
    print("="*60)
    print(" 執行「神聖切分」(The Sacred Split) ")
    print("="*60)
    
    # --- 1. 讀取完整的 CSV ---
    print(f"讀取來源 CSV: {SOURCE_CSV_PATH}")
    try:
        master_df = pd.read_csv(SOURCE_CSV_PATH)
    except FileNotFoundError:
        print(f"❌ 錯誤：找不到 {SOURCE_CSV_PATH}！請確認檔案是否存在。")
        return
        
    print(f"總資料筆數: {len(master_df)}")
    print(master_df['label'].value_counts())
    
    # --- 2. 執行「神聖」的 80/20 切分 ---
    print(f"\n正在以 80/20 比例切分資料 (random_state={RANDOM_STATE_SEED})...")
    
    # 我們只需要檔名和標籤來進行切分
    # 確保使用 stratify=master_df['label'] 讓兩邊的良性/惡性比例一致
    train_df, test_df = train_test_split(
        master_df,
        test_size=TEST_SET_SIZE,
        random_state=RANDOM_STATE_SEED,
        stratify=master_df['label']
    )
    
    print(f"訓練集 (80%) 筆數: {len(train_df)}")
    print(f"測試集 (20%) 筆數: {len(test_df)}")
    
    # --- 3. 儲存切分後的 CSV ---
    print(f"\n儲存 80% 訓練集 CSV 至: {TRAIN_CSV_PATH}")
    train_df.to_csv(TRAIN_CSV_PATH, index=False)
    
    print(f"儲存 20% 測試集 CSV 至: {TEST_CSV_PATH}")
    test_df.to_csv(TEST_CSV_PATH, index=False)
    
    # --- 4. 複製圖片 (最花時間的步驟) ---
    # 複製 80% 訓練集圖片
    copy_files(
        train_df,
        SOURCE_BENIGN_IMG_DIR,
        SOURCE_MALICIOUS_IMG_DIR,
        TRAIN_DIR_IMG
    )
    
    # 複製 20% 測試集圖片 (神聖考卷)
    copy_files(
        test_df,
        SOURCE_BENIGN_IMG_DIR,
        SOURCE_MALICIOUS_IMG_DIR,
        TEST_DIR_IMG
    )
    
    print("\n" + "="*60)
    print("✅ 「神聖切分」完成！")
    print("="*60)
    print("您現在得到了 4 個「乾淨」的新產物：")
    print(f" 1. {TRAIN_CSV_PATH} (80% 訓練集 CSV)")
    print(f" 2. {TEST_CSV_PATH} (20% 測試集 CSV)")
    print(f" 3. {TRAIN_DIR_IMG}/ (80% 訓練集圖片資料夾)")
    print(f" 4. {TEST_DIR_IMG}/ (20% 測試集圖片資料夾)")
    print("\n下一步：請使用 'Global_Train_Set_Images' 重新訓練您的 VAE。")

if __name__ == "__main__":
    main()
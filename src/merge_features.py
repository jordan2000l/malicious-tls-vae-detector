# -*- coding: utf-8 -*-
"""
步驟二：【合併】腳本

目的：
1. 讀取「完整」的 79 特徵資料庫 (certificates_complete_features.csv)
2. 讀取「黃金集」的 21 VAE 特徵 (golden_vae_features_with_z.csv)
3. 用 'filename' 當作鑰匙，將兩者合併 (merge)，
   這會「自動篩選」出那 1972 筆黃金集資料。
4. 產生兩份「公平」的考卷：
   - golden_BASELINE_79_features.csv ( Baseline 專用)
   - golden_HYBRID_100_features.csv ( Hybrid 專用)
"""
import pandas as pd
import os
import sys

# ===================================================================
# 1. ★★★ 檔案路徑設定 (請確認這兩個檔名！) ★★★
# ===================================================================

# 來源 1: 完整的 79 特徵資料庫 (包含 10000+ 筆資料)
MASTER_FEATURES_CSV = 'certificates_complete_features.csv'

# 來源 2: 您的 21 VAE 特徵 (黃金集, 1972 筆)
VAE_FEATURES_CSV = 'golden_vae_features_with_z.csv'

# 輸出 1: 只有 79 特徵的 Baseline (用於公平比較)
OUTPUT_BASELINE_CSV = 'golden_BASELINE_79_features.csv'

# 輸出 2: 合併後的 100 特徵 (豪華版)
OUTPUT_HYBRID_CSV = 'golden_HYBRID_100_features.csv'

# ===================================================================
# 2. 主程式
# ===================================================================

def merge_and_filter():
    print("="*60)
    print(" 步驟二：【合併】(產生「豪華版」資料) ")
    print("="*60)

    # --- 1. 讀取兩個 CSV 檔案 ---
    try:
        print(f"正在讀取 1: 完整特徵資料庫 {MASTER_FEATURES_CSV}...")
        df_master = pd.read_csv(MASTER_FEATURES_CSV)
        print(f" -> 找到 {len(df_master)} 筆完整資料。")
        
        print(f"\n正在讀取 2: VAE 特徵 {VAE_FEATURES_CSV}...")
        df_vae = pd.read_csv(VAE_FEATURES_CSV)
        print(f" -> 找到 {len(df_vae)} 筆黃金集 VAE 特徵。")
        
    except FileNotFoundError as e:
        print(f"❌ 錯誤：找不到檔案！ {e.filename}")
        print(f"請確認 '{MASTER_FEATURES_CSV}' 和 '{VAE_FEATURES_CSV}' 都在此資料夾中。")
        sys.exit(1)
        
    # --- 2. 準備合併用的「鑰匙」(Key) ---
    print("\n正在準備合併用的『鑰匙』(Key)...")
    
    # 這是最關鍵的陷阱：
    # 假設: master 檔的 'filename' 是 .pem, VAE 檔的 'filename' 是 .png
    # 我們需要一個統一的 key
    
    # ★★★ 如果您的檔名格式不同，請修改這裡！ ★★★
    if 'filename' in df_master.columns:
        df_master['merge_key'] = df_master['filename'].str.replace('.pem', '.png', regex=False)
    else:
        print(f"❌ 錯誤： '{MASTER_FEATURES_CSV}' 中找不到 'filename' 欄位！")
        sys.exit(1)
        
    if 'filename' in df_vae.columns:
        df_vae['merge_key'] = df_vae['filename'] # 假設 VAE 檔的 'filename' 已經是 .png
    else:
        print(f"❌ 錯誤： '{VAE_FEATURES_CSV}' 中找不到 'filename' 欄位！")
        sys.exit(1)

    print(f" -> Master key (範例): {df_master['merge_key'].iloc[0]}")
    print(f" -> VAE key (範例): {df_vae['merge_key'].iloc[0]}")

    # --- 3. 找出 VAE 特徵欄位 ---
    # 我們要從 VAE 檔案中抓取所有 'z_' 開頭的欄位，以及 'reconstruction_error...'
    vae_cols_to_keep = [col for col in df_vae.columns if col.startswith('reconstruction_error') or col.startswith('z_')]
    if not vae_cols_to_keep:
        print("❌ 錯誤：在 VAE 特徵檔中找不到 'reconstruction_error' 或 'z_' 欄位！")
        sys.exit(1)
        
    print(f"\n成功從 VAE 資料中識別出 {len(vae_cols_to_keep)} 個特徵。")
    
    # 把 key 也加進去
    df_vae_subset = df_vae[['merge_key'] + vae_cols_to_keep]

    # --- 4. 執行合併 (Merge) ---
    # 'how=inner' 會自動幫我們「篩選」出兩邊都有的樣本，也就是 1972 筆黃金集
    print(f"\n正在用 'merge_key' 合併兩個資料表...")
    df_hybrid = pd.merge(df_master, df_vae_subset, on='merge_key', how='inner')
    
    print(f" -> 合併完成！ 總筆數: {len(df_hybrid)}")
    
    if len(df_hybrid) == 0:
        print("❌ 嚴重錯誤：合併後沒有任何資料！")
        print("請檢查 'filename' 是否能正確對應 (例如 .pem vs .png)！")
        sys.exit(1)
    elif len(df_hybrid) < len(df_vae):
        print(f"⚠️ 警告：合併後的筆數 ({len(df_hybrid)}) 少於 VAE 特徵筆數 ({len(df_vae)})。")
        print("這代表您的 'certificates_complete_features.csv' 中缺少某些黃金集樣本。")

    # --- 5. 產生並儲存兩個「考卷」 ---
    
    # (考卷 A) 儲存「Baseline」版: 只有 79 特徵 (但 *只* 包含黃金集樣本)
    print(f"\n正在儲存 1: {OUTPUT_BASELINE_CSV}...")
    
    # 找出原始 79 特徵是哪些 (排除 VAE 特徵 和 merge_key)
    original_columns = [col for col in df_hybrid.columns if col not in vae_cols_to_keep and col != 'merge_key']
    df_baseline = df_hybrid[original_columns]
    
    df_baseline.to_csv(OUTPUT_BASELINE_CSV, index=False)
    print(f" -> ✅ 黃金集 Baseline ({len(df_baseline.columns)} 欄) 儲存完畢。")

    # (考卷 B) 儲存「豪華版 (Hybrid)」: 包含 79 + 21 特徵
    print(f"\n正在儲存 2: {OUTPUT_HYBRID_CSV}...")
    
    # 移除 'merge_key'
    df_hybrid_final = df_hybrid.drop(columns=['merge_key'])
    df_hybrid_final.to_csv(OUTPUT_HYBRID_CSV, index=False)
    print(f" -> ✅ 豪華版 (Hybrid) ({len(df_hybrid_final.columns)} 欄) 儲存完畢。")

    print("\n" + "="*60)
    print("🎉 步驟二【合併】完成！")
    print("="*60)
    print("您現在得到了兩份「公平」的考卷，可進入步驟三：")
    print(f" 1. {OUTPUT_BASELINE_CSV} (Baseline 考卷 - 79 特徵)")
    print(f" 2. {OUTPUT_HYBRID_CSV} (Hybrid 考卷 - 100+ 特徵)")
    print("\n下一步：請拿出您的 Random Forest 腳本，分別用這兩個檔案去訓練和評估！")

if __name__ == "__main__":
    merge_and_filter()
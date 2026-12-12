# -*- coding: utf-8 -*-
"""
VAE 黃金評估腳本 (提取重建誤差 + 潛在向量 Z)
載入純淨模型 vae_model.pth，處理黃金評估集圖片，
輸出包含 VAE 特徵的 CSV 檔案。
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
# import matplotlib.pyplot as plt # 只有儲存重建圖時需要
import csv
import numpy as np
import sys
import traceback

# ===================================================================
# 1. 設定參數 (★★★ 請根據下方說明修改 ★★★)
# ===================================================================
# --- 模型與資料夾路徑 ---
# 1. ★★★ 指向您「乾淨的」VAE 模型 ★★★
MODEL_PATH = "./vae_model_CLEAN.pth" 
# 2. ★★★ 指向您要處理的「圖片」資料夾 ★★★
# 
#         (您需要手動修改這裡，執行兩次)
# 
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base_dir = os.getcwd()
#
#         (範例：第一次執行時)
# BENIGN_IMAGE_DIR = os.path.join(base_dir, "Global_Train_Set_Images", "benign")
# MALICIOUS_IMAGE_DIR = os.path.join(base_dir, "Global_Train_Set_Images", "malicious")
#
#         (範例：第二次執行時)
# BENIGN_IMAGE_DIR = os.path.join(base_dir, "Global_Test_Set_Images", "benign")
# MALICIOUS_IMAGE_DIR = os.path.join(base_dir, "Global_Test_Set_Images", "malicious")
#
#         (★★★ 請改成您「真實」的路徑！ ★★★)
BENIGN_IMAGE_DIR = "PATH_TO_YOUR_BENIGN_IMAGES"
MALICIOUS_IMAGE_DIR = "PATH_TO_YOUR_MALICIOUS_IMAGES"

# 3. ★★★ 輸出的 CSV 檔名 (您也要改) ★★★
#
#         (範例：第一次執行時)
# OUTPUT_CSV_PATH_WITH_Z = os.path.join(base_dir, "train_vae_features.csv") 
#
#         (範例：第二次執行時)
# OUTPUT_CSV_PATH_WITH_Z = os.path.join(base_dir, "test_vae_features.csv") 
#
OUTPUT_CSV_PATH_WITH_Z = "NAME_OF_YOUR_OUTPUT.csv"

# --- 模型與圖片規格 (必須與訓練 vae_model_CLEAN.pth 時完全一致) ---
image_shape = (30, 1280) # ★★★ 再次確認圖片高度 ★★★
input_dim = image_shape[0] * image_shape[1]
latent_dim_from_train = 20 # ★★★ 確認潛在維度 ★★★

# ===================================================================
# 2. VAE 模型定義 (必須與訓練時儲存的模型結構完全相同)
# ===================================================================
class VAE(nn.Module):
    def __init__(self, input_dim=input_dim, latent_dim=latent_dim_from_train):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.mu_layer = nn.Linear(256, latent_dim)
        self.logvar_layer = nn.Linear(256, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            nn.Sigmoid() 
        )

    def encode(self, x_flat):
        h = self.encoder(x_flat)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar); eps = torch.randn_like(std); return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        mu, logvar = self.encode(x_flat)
        # 我們在提取特徵時，並不需要 reparameterize
        # z = self.reparameterize(mu, logvar) 
        # recon_flat = self.decode(z)
        
        # ★★★ 修正：forward 應該要返回 mu 和 recon_flat ★★★
        z_deterministic = mu # 在評估時，我們通常使用 mu 作為 Z 的代表
        recon_flat = self.decode(z_deterministic)
        return recon_flat, mu, logvar

# ===================================================================
# 3. 輔助函數：處理單一資料夾 (★ 已修改以提取 Z ★)
# ===================================================================
def process_directory(image_dir, label, model, device, transform):
    """
    處理指定資料夾中的所有圖片，計算重建誤差並提取潛在向量 Z。
    返回: [[filename, error, label, z0, z1, ..., z19], ...]
    """
    results = []
    processed_count = 0

    print(f"\n--- 開始處理資料夾: {image_dir} (標籤: {label}) ---")
    if not os.path.isdir(image_dir):
        print(f"❌ 錯誤：找不到資料夾 {image_dir}")
        return results

    try:
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        image_files.sort() # 確保順序
        total_files = len(image_files)
        print(f"找到 {total_files} 張圖片。")

        if total_files == 0:
            print("     資料夾為空，跳過處理。")
            return results

        for filename in image_files:
            processed_count += 1
            image_path = os.path.join(image_dir, filename)
            try:
                img_pil = Image.open(image_path).convert("L")
                img_tensor = transform(img_pil).unsqueeze(0).to(device)

                with torch.no_grad():
                    img_flat = img_tensor.view(1, -1)
                    
                    # ★★★ 關鍵點 1：從模型獲取 recon_flat 和 mu ★★★
                    recon_flat, mu, logvar = model(img_flat)

                    # 計算 BCE Mean 重建誤差
                    recon_clamped = torch.clamp(recon_flat, 1e-8, 1.0 - 1e-8)
                    img_clamped = torch.clamp(img_flat, 1e-8, 1.0 - 1e-8)
                    error = F.binary_cross_entropy(recon_clamped, img_clamped, reduction='mean')
                    error_value = error.item()

                    # ★★★ 關鍵點 2：提取潛在向量 Z (使用 mu) ★★★
                    latent_vector_z = mu.cpu().numpy().flatten()

                # ★★★ 關鍵點 3：將 Z 向量加入結果列表 ★★★
                # 確保檔名是 .png (或您需要的格式)，以便之後合併
                # 假設 filename 已經是 .png
                result_row = [filename, error_value, label]
                result_row.extend(latent_vector_z.tolist()) # 將 numpy array 轉為 list
                results.append(result_row)

                if processed_count % 100 == 0 or processed_count == total_files:
                    print(f"     進度: {processed_count}/{total_files}")

            except FileNotFoundError:
                print(f"     [錯誤] 找不到圖片檔案: {image_path}")
                continue
            except Exception as e_proc:
                print(f"     [錯誤] 處理圖片 {filename} 時發生錯誤: {e_proc}")
                traceback.print_exc()
                continue

    except Exception as e_list:
        print(f"❌ 錯誤：列出或處理資料夾 {image_dir} 中的檔案時失敗: {e_list}")

    print(f"--- 資料夾處理完成: {image_dir} ---")
    print(f"     成功處理圖片: {len(results)}")
    return results

# ===================================================================
# 4. 主程式 (執行評估 + 儲存含 Z 的 CSV)
# ===================================================================
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    # --- 檢查路徑 ---
    print("\n--- 正在檢查路徑設定 ---")
    paths_ok = True
    if not os.path.isfile(MODEL_PATH):
        print(f"❌ 錯誤：找不到模型檔案: {MODEL_PATH}")
        paths_ok = False
    else:
        print(f"✅ 模型路徑正確: {MODEL_PATH}")
    
    # ★★★ 修改：使用新的路徑變數 ★★★
    if not os.path.isdir(BENIGN_IMAGE_DIR):
        print(f"❌ 錯誤：找不到良性圖片資料夾: {BENIGN_IMAGE_DIR}")
        paths_ok = False
    else:
        print(f"✅ 良性圖片路徑正確: {BENIGN_IMAGE_DIR}")
    if not os.path.isdir(MALICIOUS_IMAGE_DIR):
        print(f"❌ 錯誤：找不到惡性圖片資料夾: {MALICIOUS_IMAGE_DIR}")
        paths_ok = False
    else:
        print(f"✅ 惡性圖片路徑正確: {MALICIOUS_IMAGE_DIR}")

    if not paths_ok:
        print("\n錯誤：一個或多個必要路徑不正確，請修改程式碼中的路徑設定後再試。")
        sys.exit(1)
    else:
        print("--- 路徑檢查完畢 ---")


    # --- 載入模型 ---
    print(f"\n正在載入 VAE 模型: {MODEL_PATH}")
    model = VAE(input_dim=input_dim, latent_dim=latent_dim_from_train).to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"成功載入模型權重！")
    except Exception as e:
        print(f"❌ 載入模型 {MODEL_PATH} 時發生嚴重錯誤: {e}")
        traceback.print_exc()
        sys.exit(1)

    model.eval() # 設定為評估模式

    # --- 準備圖片轉換 ---
    transform = transforms.Compose([
        transforms.Resize(image_shape),
        transforms.ToTensor()
    ])

    # --- 處理評估集 ---
    all_results = [] # 儲存 [[filename, error, label, z0, ..., z19], ...]

    # 處理良性樣本
    benign_results = process_directory(
        image_dir=BENIGN_IMAGE_DIR, # ★★★ 修改 ★★★
        label=0, # 真實標籤為 0
        model=model,
        device=device,
        transform=transform
    )
    all_results.extend(benign_results)

    # 處理惡性樣本
    malicious_results = process_directory(
        image_dir=MALICIOUS_IMAGE_DIR, # ★★★ 修改 ★★★
        label=1, # 真實標籤為 1
        model=model,
        device=device,
        transform=transform
    )
    all_results.extend(malicious_results)

    # --- 儲存包含 Z 的結果到新 CSV ---
    if all_results:
        # ★★★ 使用新的 CSV 路徑變數 ★★★
        print(f"\n--- 正在將 {len(all_results)} 筆結果 (含潛在向量 Z) 儲存至 CSV ---")
        try:
            os.makedirs(os.path.dirname(OUTPUT_CSV_PATH_WITH_Z), exist_ok=True)
            with open(OUTPUT_CSV_PATH_WITH_Z, 'w', newline='', encoding='utf-8') as csvfile: 
                writer = csv.writer(csvfile)

                # ★★★ 關鍵點 4：修改 CSV 標頭 ★★★
                header = ['filename', 'reconstruction_error_bce_mean', 'true_label']
                if latent_dim_from_train > 0 :
                    header.extend([f'z_{i}' for i in range(latent_dim_from_train)])
                else:
                    print("警告: latent_dim_from_train 為 0， Z 向量未加入標頭。")
                writer.writerow(header) # 寫入包含 Z 的標頭

                # 寫入所有資料 (all_results 已包含 Z)
                writer.writerows(all_results)

            print(f"✅ 成功儲存 VAE 特徵結果至: {OUTPUT_CSV_PATH_WITH_Z}") 

        except Exception as e:
            print(f"❌ 儲存 CSV 檔案 '{OUTPUT_CSV_PATH_WITH_Z}' 時發生錯誤: {e}") 
            traceback.print_exc()

    else:
        print("\n--- 未處理任何圖片（可能資料夾為空或讀取失敗），處理結束。 ---")
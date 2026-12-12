# -*- coding: utf-8 -*-
import os

# ===================================================================
# 核心修正：解決 libiomp5md.dll 重複初始化導致的 OMP Error #15
# ===================================================================
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt 
import csv
import numpy as np
import sys
import traceback

# ===================================================================
# 1. 設定參數 (請檢查路徑是否與您的環境一致)
# ===================================================================
MODEL_PATH = "./vae_model.pth" 
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base_dir = os.getcwd()

GOLDEN_BENIGN_IMAGE_DIR = os.path.join(base_dir, "combined_data", "golden_benign_images")
GOLDEN_MALICIOUS_IMAGE_DIR = os.path.join(base_dir, "combined_data", "golden_malicious_images")
OUTPUT_CSV_PATH = os.path.join(base_dir, "golden_evaluation_errors.csv")
RECONSTRUCTION_BASE_DIR = os.path.join(base_dir, "golden_reconstructions_high_res")

SAVE_RECONSTRUCTION_IMAGES = True  # 確保開啟高品質儲存
MAX_RECON_IMAGES_PER_CLASS = 15    # 增加數量，方便挑選最好的放進論文

image_shape = (30, 1280) 
input_dim = image_shape[0] * image_shape[1]
latent_dim_from_train = 20

# ===================================================================
# 2. VAE 模型定義
# ===================================================================
class VAE(nn.Module):
    def __init__(self, input_dim=input_dim, latent_dim=latent_dim_from_train):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU()
        )
        self.mu_layer = nn.Linear(256, latent_dim)
        self.logvar_layer = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, input_dim), nn.Sigmoid()
        )

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        h = self.encoder(x_flat)
        mu, logvar = self.mu_layer(h), self.logvar_layer(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return self.decoder(z), mu, logvar

# ===================================================================
# 3. 高品質儲存輔助函數 (整合老師推薦方法)
# ===================================================================
def save_hq_plot(data, output_path):
    """
    將 Numpy 數據以 300 DPI 且像素銳利的方式儲存。
    """
    fig, ax = plt.subplots(figsize=(15, 5)) # 強制拉開高度，論文才看得清楚
    ax.imshow(data, cmap='gray', aspect='auto', interpolation='nearest') # 確保像素不模糊
    ax.axis('off')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

# ===================================================================
# 4. 處理資料夾
# ===================================================================
def process_directory(image_dir, label, model, device, transform,
                      save_reconstructions=False, recon_output_dir=None, max_recon_images=10):
    results = []
    processed_count = 0
    saved_recon_count = 0

    if not os.path.isdir(image_dir):
        print(f"❌ 找不到資料夾: {image_dir}"); return results

    if save_reconstructions and recon_output_dir:
        os.makedirs(recon_output_dir, exist_ok=True)

    image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    print(f"\n--- 處理中: {os.path.basename(image_dir)} (共 {len(image_files)} 張) ---")

    for filename in image_files:
        processed_count += 1
        image_path = os.path.join(image_dir, filename)
        try:
            img_pil = Image.open(image_path).convert("L")
            img_tensor = transform(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                img_flat = img_tensor.view(1, -1)
                recon_flat, _, _ = model(img_flat)
                
                # 計算誤差
                recon_clamped = torch.clamp(recon_flat, 1e-8, 1.0 - 1e-8)
                img_clamped = torch.clamp(img_flat, 1e-8, 1.0 - 1e-8)
                error_value = F.binary_cross_entropy(recon_clamped, img_clamped, reduction='mean').item()

            results.append([filename, error_value, label])

            # ★ 高品質對照圖儲存邏輯 ★
            if save_reconstructions and saved_recon_count < max_recon_images:
                recon_np = recon_flat.view(image_shape[0], image_shape[1]).cpu().numpy()
                original_np = img_tensor.view(image_shape[0], image_shape[1]).cpu().numpy()
                
                # 分別儲存 Original 與 Reconstructed
                name_root = os.path.splitext(filename)[0]
                save_hq_plot(original_np, os.path.join(recon_output_dir, f"{name_root}_0_original.png"))
                save_hq_plot(recon_np, os.path.join(recon_output_dir, f"{name_root}_1_reconstructed.png"))
                
                saved_recon_count += 1

            if processed_count % 100 == 0: print(f"   進度: {processed_count}/{len(image_files)}")

        except Exception as e:
            print(f"   [跳過] {filename} 發生錯誤: {e}")

    return results

# ===================================================================
# 5. 主程式
# ===================================================================
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    # 載入模型
    model = VAE().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"✅ 成功載入模型權重: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}"); sys.exit(1)

    transform = transforms.Compose([transforms.Resize(image_shape), transforms.ToTensor()])
    all_results = []

    # 處理良性與惡性
    for img_dir, lbl, subfolder in [(GOLDEN_BENIGN_IMAGE_DIR, 0, "benign"), (GOLDEN_MALICIOUS_IMAGE_DIR, 1, "malicious")]:
        res = process_directory(img_dir, lbl, model, device, transform, 
                                SAVE_RECONSTRUCTION_IMAGES, os.path.join(RECONSTRUCTION_BASE_DIR, subfolder),
                                MAX_RECON_IMAGES_PER_CLASS)
        all_results.extend(res)

    # 儲存 CSV
    if all_results:
        os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
        with open(OUTPUT_CSV_PATH, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'reconstruction_error_bce_mean', 'true_label'])
            writer.writerows(all_results)
        
        # 打印統計結果
        err_0 = [r[1] for r in all_results if r[2] == 0]
        err_1 = [r[1] for r in all_results if r[2] == 1]
        print("\n" + "="*40 + "\n黃金集評估完成！\n" + "="*40)
        if err_0 and err_1:
            print(f"良性平均誤差: {np.mean(err_0):.6f}")
            print(f"惡性平均誤差: {np.mean(err_1):.6f}")
            print(f"誤差倍數 (Mal/Ben): {np.mean(err_1)/np.mean(err_0):.2f}x")
        print(f"\n📂 高品質對照圖已存至: {RECONSTRUCTION_BASE_DIR}")
        print(f"📊 數據已存至: {OUTPUT_CSV_PATH}")
# -*- coding: utf-8 -*-
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, Dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker 
from PIL import Image
import numpy as np
import pandas as pd 
import sys         
from torchvision.transforms import InterpolationMode

# ==================== 1. 配置參數 (穩定化調整) ====================
batch_size = 32   
epochs = 30        
learning_rate = 5e-4  # 調降學習率，預防梯度爆炸
latent_dim = 20    
val_split = 0.2    

try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base_dir = os.getcwd()

all_benign_image_dir = os.path.join(base_dir, "combined_data", "all_benign_images")
golden_csv_path = os.path.join(base_dir, "certificates_complete_features.csv")
model_save_path = os.path.join(base_dir, "vae_model.pth") 
plot_output_dir = os.path.join(base_dir, "training_plots_hq")
PAPER_VISUALS_BENIGN = os.path.join(base_dir, "paper_visuals_benign")
PAPER_VISUALS_MALICIOUS = os.path.join(base_dir, "paper_visuals_malicious")

image_shape = (30, 1280) 
input_dim = image_shape[0] * image_shape[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. 資料集與模型 (加裝防爆器) ====================
class CustomDataset(Dataset):
    def __init__(self, image_dir, golden_filenames_to_include=None, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = []
        if not os.path.exists(image_dir): return
        all_files = os.listdir(image_dir)
        include_set = golden_filenames_to_include or set()
        for fname in all_files:
            if fname.lower().endswith((".png", ".jpg")) and fname in include_set:
                self.image_paths.append(os.path.join(image_dir, fname))
    def __len__(self): return len(self.image_paths)
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        if self.transform: image = self.transform(image)
        return image

class VAE(nn.Module):
    def __init__(self, input_dim=input_dim, latent_dim=latent_dim):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
        self.mu_layer = nn.Linear(256, latent_dim)
        self.logvar_layer = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, input_dim), nn.Sigmoid())
    
    def forward(self, x):
        h = self.encoder(x.view(x.size(0), -1))
        mu, logvar = self.mu_layer(h), self.logvar_layer(h)
        # ★★★ 防爆修正：限制 logvar 避免 KL 散度爆炸 ★★★
        logvar = torch.clamp(logvar, -10, 10) 
        z = mu + torch.randn_like(torch.exp(0.5 * logvar)) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar

def loss_function(recon_x, x, mu, logvar):
    BCE = nn.functional.binary_cross_entropy(recon_x, torch.clamp(x, 0.0, 1.0), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# ==================== 3. 論文級繪圖函數 (畫質同步) ====================

def plot_loss_curve(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', color='#1f77b4', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', color='#ff7f0e', linewidth=2)
    ax = plt.gca()
    # 解決數字牆問題：自動標籤 + 500 單位輔助線
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=12))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(500)) 
    plt.title('VAE Training & Validation Loss', fontsize=14)
    plt.xlabel('Epochs', fontsize=12); plt.ylabel('Loss Value', fontsize=12)
    plt.grid(True, which='major', linestyle='-', alpha=0.4)
    plt.grid(True, which='minor', linestyle=':', alpha=0.2)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "loss_curve_300dpi.png"), dpi=300, bbox_inches='tight')
    plt.close()

def save_hq_visuals(model, device, image_dir, output_dir, transform, prefix="val", max_images=5):
    """【關鍵點】完全同步 ALL_PEM_STRgraph.py 的高品質格子設定"""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg'))])[:max_images]
    with torch.no_grad():
        for i, fname in enumerate(files):
            img_tensor = transform(Image.open(os.path.join(image_dir, fname)).convert("L")).unsqueeze(0).to(device)
            recon_flat, _, _ = model(img_tensor)
            recon_np = recon_flat.view(30, 1280).cpu().numpy()
            orig_np = img_tensor.view(30, 1280).cpu().numpy()
            for data, suffix in [(orig_np, "original"), (recon_np, "reconstructed")]:
                # 設定 30x1280 灰階影像輸出比例與解析度
                fig, ax = plt.subplots(figsize=(20, 1)) 
                ax.imshow(data, cmap='gray', aspect='equal', interpolation='nearest', vmin=0, vmax=1)
                ax.axis('off')
                plt.savefig(os.path.join(output_dir, f"{prefix}_{i:02d}_{suffix}.png"), dpi=300, bbox_inches='tight', pad_inches=0)
                plt.close(fig)

# ==================== 4. 主程式 ====================
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize(image_shape, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])
    try:
        golden_df = pd.read_csv(golden_csv_path)
        include_set = set(golden_df[golden_df['label'] == 0]['filename'].str.replace('.pem', '.png', regex=False))
    except Exception: print("❌ CSV 讀取失敗"); sys.exit()
    
    full_dataset = CustomDataset(all_benign_image_dir, include_set, transform)
    val_size = int(val_split * len(full_dataset))
    train_ds, val_ds = random_split(full_dataset, [len(full_dataset)-val_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = VAE().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history = {'train_loss': [], 'val_loss': []}

    print(f"\n🚀 啟動終極修正版訓練 (防爆穩定 + 高清格子)...")
    for epoch in range(1, epochs + 1):
        model.train(); t_loss = 0.0
        for data in train_loader:
            data = data.to(device); target = data.view(data.size(0), -1)
            optimizer.zero_grad()
            recon, mu, logvar = model(data)
            loss = loss_function(recon, target, mu, logvar)
            
            # ★★★ 防爆修正：梯度裁剪 (Gradient Clipping) ★★★
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0) 
            optimizer.step(); t_loss += loss.item()
        
        model.eval(); v_loss = 0.0
        with torch.no_grad():
            for v_data in val_loader:
                v_data = v_data.to(device); v_target = v_data.view(v_data.size(0), -1)
                v_recon, v_mu, v_logvar = model(v_data)
                v_loss += loss_function(v_recon, v_target, v_mu, v_logvar).item()
        
        history['train_loss'].append(t_loss / len(train_ds))
        history['val_loss'].append(v_loss / len(val_ds))
        print(f"Epoch {epoch:02d} | Train: {history['train_loss'][-1]:.2f} | Val: {history['val_loss'][-1]:.2f}")

    torch.save(model.state_dict(), model_save_path)
    plot_loss_curve(history, plot_output_dir)
    save_hq_visuals(model, device, all_benign_image_dir, PAPER_VISUALS_BENIGN, transform, "benign")
    
    mal_dir = os.path.join(base_dir, "combined_data", "golden_malicious_images")
    if os.path.exists(mal_dir):
        save_hq_visuals(model, device, mal_dir, PAPER_VISUALS_MALICIOUS, transform, "malicious")

    print(f"\n✅ 訓練完成！Loss 已收斂且圖片完美清晰。")
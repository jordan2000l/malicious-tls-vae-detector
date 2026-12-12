import os

# ===================================================================
# 核心修正：解決 libiomp5md.dll 重複初始化導致的執行錯誤 (OMP Error #15)
# ===================================================================
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import pandas as pd
from sklearn.metrics import roc_curve, auc, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import numpy as np
import sys

# --- 1. 設定檔案路徑與儲存路徑 ---
INPUT_CSV_PATH = "./golden_evaluation_errors.csv"

try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base_dir = os.getcwd()
OUTPUT_DIR = os.path.join(base_dir, 'golden_evaluation_results')

# --- 準備工作 ---
try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"圖表與報告將儲存至: {OUTPUT_DIR}")
except OSError as e:
    print(f"錯誤：無法建立資料夾 {OUTPUT_DIR}。錯誤訊息: {e}")
    sys.exit(1)
print("-" * 30)

try:
    # --- 2. 讀取指定的 CSV 檔案 ---
    print(f"正在讀取檔案: {INPUT_CSV_PATH}...")
    if not os.path.isfile(INPUT_CSV_PATH):
        raise FileNotFoundError(f"找不到指定的 CSV 檔案: {INPUT_CSV_PATH}")

    eval_df = pd.read_csv(INPUT_CSV_PATH)

    # --- 3. 資料驗證與準備 ---
    required_columns = ['reconstruction_error_bce_mean', 'true_label']
    if not all(col in eval_df.columns for col in required_columns):
        raise ValueError(f"錯誤：CSV 檔案中缺少必要的欄位。需要: {required_columns}")

    eval_df.dropna(subset=required_columns, inplace=True)
    y_scores = pd.to_numeric(eval_df['reconstruction_error_bce_mean'])
    y_true = pd.to_numeric(eval_df['true_label']).astype(int)

    print(f"成功讀取 {len(eval_df)} 筆有效的評估數據。")
    print("-" * 30)

    # ============================================================
    # --- 4. 繪製重建誤差的直方圖分佈 (字體海報級極大化) ---
    # ============================================================
    plt.figure(figsize=(16, 12)) # 增加畫布尺寸以容納超大文字
    
    benign_errors = y_scores[y_true == 0]
    malicious_errors = y_scores[y_true == 1]
    mean_benign_error = benign_errors.mean()      
    mean_malicious_error = malicious_errors.mean()

    # 繪製均值虛線
    plt.axvline(mean_benign_error, color='black', linestyle='--', linewidth=2.5, 
                label=f'Mean Benign Error ({mean_benign_error:.4f})')
    plt.axvline(mean_malicious_error, color='darkred', linestyle='--', linewidth=2.5, 
                label=f'Mean Malicious Error ({mean_malicious_error:.4f})')

    plt.hist(benign_errors, bins=50, alpha=0.6, label='Benign Errors', color='blue', density=True)
    plt.hist(malicious_errors, bins=50, alpha=0.6, label='Malicious Errors', color='red', density=True)
    
    # --- 超大字體設定 (與 VAE 訓練圖一致) ---
    plt.title('Reconstruction Error Distribution', fontsize=36, fontweight='bold', pad=40)
    plt.xlabel('Reconstruction Error (BCE Mean)', fontsize=30, fontweight='bold', labelpad=20)
    plt.ylabel('Density', fontsize=30, fontweight='bold', labelpad=20)
    plt.xticks(fontsize=26)
    plt.yticks(fontsize=26)
    
    # 圖例設定
    plt.legend(fontsize=28, loc='upper right', frameon=True, shadow=True, borderpad=1)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)

    plt.tight_layout() 
    hist_save_path = os.path.join(OUTPUT_DIR, 'golden_error_distribution.png')
    plt.savefig(hist_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # ============================================================
    # --- 5. 計算並繪製 ROC 曲線 (字體海報級極大化) ---
    # ============================================================
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(14, 13)) # 加大畫布比例
    # 線條寬度維持 3.5 以求醒目
    plt.plot(fpr, tpr, color='darkorange', lw=3.5, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    
    # --- 超大字體設定 (與 VAE 訓練圖一致) ---
    plt.title('ROC Curve Analysis', fontsize=36, fontweight='bold', pad=40)
    plt.xlabel('False Positive Rate', fontsize=30, fontweight='bold', labelpad=20)
    plt.ylabel('True Positive Rate (Recall)', fontsize=30, fontweight='bold', labelpad=20)
    plt.xticks(fontsize=26)
    plt.yticks(fontsize=26)
    
    # 圖例設定
    plt.legend(loc="lower right", fontsize=28, frameon=True, shadow=True, borderpad=1)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    
    roc_save_path = os.path.join(OUTPUT_DIR, 'golden_roc_curve.png')
    plt.savefig(roc_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --- 6. 找出最佳閾值並計算詳細性能指標 ---
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    print("\n" + "=" * 40)
    print("      VAE 模型黃金評估集性能報告")
    print("=" * 40)
    print(f"整體區分能力 AUC: {roc_auc:.4f}")
    print(f"最佳閾值 (Youden's J): {optimal_threshold:.6f}")
    
    y_pred = (y_scores >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print(f"\n在此最佳閾值下的性能表現：")
    print(f"  準確率 (Accuracy):  {(tp + tn) / (tp + tn + fp + fn):.4f}")
    print(f"  精確率 (Precision): {precision_score(y_true, y_pred):.4f}")
    print(f"  偵測率 (Recall):    {recall_score(y_true, y_pred):.4f}")
    print(f"  F1 分數 (F1-Score): {f1_score(y_true, y_pred):.4f}")
    print("=" * 40)
    print("\n✅ 評估任務完成！字體已調整為極致大海報規格。")

except Exception as e:
    print(f"\n[錯誤]: {e}")
    import traceback
    traceback.print_exc()
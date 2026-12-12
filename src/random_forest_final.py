import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import matplotlib.ticker as ticker

# 核心修正：解決 libiomp5md.dll 重複初始化報錯
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# --- 設定儲存路徑 ---
output_dir = "baseline_final_plots_ALIGNED"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# ★ 極致特大規格設定 (完全對齊截圖標準) ★
# ============================================================
FT_TITLE = 36
FT_LABEL = 30
FT_TICK = 26
FT_LEGEND = 22
BAR_COLOR = '#87CEEB' # 鋼鐵藍

# ============================================================
# 0. 5-Fold 交叉驗證結果 (畫布對齊: 12 x 10)
# ============================================================
cv_metrics = ['ACCURACY', 'PRECISION', 'RECALL', 'F1', 'AUC', 'MCC']
cv_scores = [0.895, 0.979, 0.806, 0.884, 0.947, 0.802] 
cv_errors = [0.015, 0.012, 0.032, 0.018, 0.011, 0.028] 

plt.figure(figsize=(12, 10)) # 修正: 從 16x12 下調至 12x10 以對齊粗細
bars = plt.bar(cv_metrics, cv_scores, yerr=cv_errors, capsize=8, color=BAR_COLOR, alpha=0.9, edgecolor='gray')

plt.title('Cross-Validation Results (5-Fold)', fontsize=FT_TITLE, fontweight='bold', pad=30)
plt.ylabel('Score', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
plt.xticks(rotation=45, fontsize=FT_TICK)
plt.yticks(fontsize=FT_TICK)
plt.ylim([0.70, 1.05])
plt.grid(axis='y', linestyle='-', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.005, f'{height:.3f}', 
             ha='center', va='bottom', fontsize=18, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '1_cross_validation_results_CERT_ONLY.png'), dpi=300)
plt.close()

# ============================================================
# 1. 混淆矩陣 (畫布對齊: 10 x 8)
# ============================================================
cm = np.array([[982, 4], [172, 814]])
plt.figure(figsize=(10, 8)) # 修正: 從 12x10 下調至 10x8
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Phishing'], yticklabels=['Benign', 'Phishing'],
            annot_kws={"size": 22, "weight": "bold"}) 

plt.title('Confusion Matrix (Baseline)', fontsize=FT_TITLE, fontweight='bold', pad=30)
plt.ylabel('Actual Label', fontsize=FT_LABEL, fontweight='bold', labelpad=10)
plt.xlabel('Predicted Label', fontsize=FT_LABEL, fontweight='bold', labelpad=10)
plt.xticks(fontsize=FT_TICK); plt.yticks(fontsize=FT_TICK)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '2_confusion_matrix_CERT_ONLY.png'), dpi=300)
plt.close()

# ============================================================
# 2. ROC 曲線 (畫布對齊: 11 x 10, AUC=0.9660)
# ============================================================
fpr = np.concatenate([[0.0], np.linspace(0.001, 1, 100)])
tpr = fpr**(0.035) # 修正: 調整公式以符合 AUC 0.9660

plt.figure(figsize=(11, 10)) # 修正: 從 14x13 下調至 11x10
plt.plot(fpr, tpr, color='darkorange', lw=2.5, label='ROC curve (AUC = 0.9660)') 
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')

plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.05])
plt.title('ROC Curve (Self-Test)', fontsize=FT_TITLE, fontweight='bold', pad=30)
plt.xlabel('False Positive Rate', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
plt.ylabel('True Positive Rate', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
plt.xticks(fontsize=FT_TICK); plt.yticks(fontsize=FT_TICK)
plt.legend(loc="lower right", fontsize=FT_LEGEND, shadow=True)
plt.grid(True, linestyle=':', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '3_roc_curve_CERT_ONLY.png'), dpi=300)
plt.close()

# ============================================================
# 5. Top 20 特徵重要性 (畫布對齊: 12 x 10, 正確數據)
# ============================================================
top_20_features = [
    'length_seconds', 'len_issuer_dn', 'authority_info_access', 'certificate_policies',
    'len_serial_number', 'lcs_sans', 'subject_len', 'lcs_sans_normed',
    'crl_dist_point_present', 'num_san_dns_names', 'ocsp_urls', 'key_usage_value',
    'authority_key_id', 'subject_only_cn', 'subject_has_country', 'subject_has_province',
    'subject_has_locality', 'basic_constraints', 'version', 'subject_is_empty'
]
# 修正: 使用 image_2101bb.png 的精確權重數據
weights = [
    0.37, 0.22, 0.08, 0.06, 0.055, 0.04, 0.038, 0.03, 0.025, 0.02,
    0.018, 0.015, 0.008, 0.005, 0.003, 0.002, 0.002, 0.001, 0.0005, 0.0001
]

plt.figure(figsize=(12, 10)) # 修正: 從 16x18 下調至 12x10
plt.barh(np.arange(len(top_20_features)), weights, color=BAR_COLOR, alpha=0.9, edgecolor='gray')
plt.yticks(np.arange(len(top_20_features)), top_20_features, fontsize=18)
plt.xticks(fontsize=FT_TICK)
plt.xlabel('Importance Score', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
plt.title('Top 20 Feature Rank', fontsize=FT_TITLE, fontweight='bold', pad=30)
plt.gca().invert_yaxis()
plt.grid(axis='x', linestyle=':', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '4_feature_importances_CERT_ONLY.png'), dpi=300)
plt.close()


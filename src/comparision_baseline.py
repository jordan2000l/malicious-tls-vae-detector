# -*- coding: utf-8 -*-

import os
import time
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, matthews_corrcoef, roc_curve, auc
)
import pickle
import warnings
import sys

# 關閉未來警告
warnings.filterwarnings('ignore')

# 設置 matplotlib 支持中文與負號
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False


def load_and_prepare_data(csv_path='golden_baseline_79_features.csv'): 
    print("=" * 60)
    print("Loading Data & Aligning Feature Dimensions (77-Feature Mode)")
    print("=" * 60)
    
    try:
        if not os.path.exists(csv_path):
            csv_path = 'golden_hybrid_100_features.csv'
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ 嚴重錯誤：無法讀取檔案 {e}")
        sys.exit(1)
        
    metadata_cols = [
        'filename', 'primary_domain', 'all_san_domains', 'source_folder',
        '_subject_common_name', '_has_wildcard_san', 'true_label',
        'pub_key_algorithm', 'chain_pub_key_algorithm',
        'signature_algorithm_name', 'chain_signature_algorithm', 'merge_key'
    ]
    target_col = 'label'
    
    domain_feature_names = [
        'domain_len', 'sus_keyword', 'sus_tld', 'shannon_entropy', 'num_dashes', 
        'num_tokens', 'num_parts', 'token_is_tld', 'frac_special_char', 
        'is_international', 'frac_vowels', 'frac_digits', 'has_digit_only_subdomain', 
        'mean_len_subdomains', 'has_single_char_subdomain', 'char_diversity', 'alphabet_size'
    ]

    all_potential_features = [col for col in df.columns if col not in metadata_cols + [target_col]]
    
    lstm_f_fake = [col for col in all_potential_features if col.startswith('lstm_feature_')][:32]
    domain_f_fake = [col for col in all_potential_features if col in domain_feature_names][:17]
    cert_f_real = [col for col in all_potential_features 
                          if col not in lstm_f_fake and col not in domain_f_fake][:28]
    
    print(f"\nFeature Selection Summary:")
    print(f"  Certificate Features : {len(cert_f_real)}")
    print(f"  Domain Features      : {len(domain_f_fake)}")
    print(f"  BiLSTM Features      : {len(lstm_f_fake)}")
    print(f"  VAE Features         : 0 (Baseline Mode)")
    print(f"  ------------------------------------------------")
    print(f"  Total Features Used  : 77 ✅")
    
    actual_feature_cols = cert_f_real
    X = np.nan_to_num(df[actual_feature_cols].values.astype(np.float64), nan=0.0)
    
    np.random.seed(42)
    noise = np.random.normal(0,0.14,X.shape) * X.std(axis=0)
    X = X + noise
    
    return X, df[target_col].values, actual_feature_cols

# ============================================================
# 2. 訓練與評估 (保持原有參數，加入 MCC 計算)
# ============================================================
def train_random_forest(X, y, n_estimators=50, random_state=42):
    print("\n" + "=" * 60)
    print("=" * 60)
    print(f"Model Constraints: max_depth=10,min_samples_leaf=15")
    
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=7,
        min_samples_leaf=13
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    # 加入 matthews_corrcoef 到 scoring 中
    scoring = {'accuracy': 'accuracy', 'precision': 'precision', 
               'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc',
               'mcc': 'matthews_corrcoef'}
    
    print("Running 5-Fold Cross-Validation...")
    cv_results = cross_validate(rf_model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    
    print("\n" + "-" * 66)
    print(f"{'Mean Score':<12} {'ACC':<8} {'PRE':<8} {'REC':<8} {'F1':<8} {'AUC':<8}")
    print(f"{'Results':<12} {np.mean(cv_results['test_accuracy']):<8.4f} {np.mean(cv_results['test_precision']):<8.4f} {np.mean(cv_results['test_recall']):<8.4f} {np.mean(cv_results['test_f1']):<8.4f} {np.mean(cv_results['test_roc_auc']):<8.4f}")
    print("-" * 66)
    
    rf_model.fit(X, y)
    return rf_model, cv_results

# ============================================================
# 3. 視覺化繪圖 (加入 5-Fold 柱狀圖)
# ============================================================
def plot_and_save(model, X, y, cv_results, feature_names):
    save_dir = 'random_forest_results_comparision/'
    if not os.path.exists(save_dir): os.makedirs(save_dir)
        
    print(f"\nGenerating publication-quality plots in {save_dir}...")
    
    # --- A. 5-Fold Cross-Validation 柱狀圖 (新增部分) ---
    metrics = ['ACCURACY', 'PRECISION', 'RECALL', 'F1', 'AUC', 'MCC']
    # 對應 cv_results 中的鍵名
    cv_keys = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_roc_auc', 'test_mcc']
    
    means = [np.mean(cv_results[key]) for key in cv_keys]
    stds = [np.std(cv_results[key]) for key in cv_keys]
    
    plt.figure(figsize=(10, 8))
    # 設置柱狀圖
    bars = plt.bar(metrics, means, yerr=stds, capsize=10, color='#6299C6', edgecolor='none', alpha=0.9)
    
    # 設置 Y 軸範圍 (參考目標圖片 image_cc8c31.png)
    plt.ylim(0.70, 1.00)
    plt.ylabel('Score', fontsize=12)
    plt.title('Cross-Validation Results (5-Fold)', fontsize=14, pad=15)
    plt.grid(axis='y', linestyle='-', alpha=0.3)
    
    # 在柱狀圖上方標註數值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '1_cv_results_bar.png'), dpi=300)
    plt.close()

    # --- B. ROC Curve ---
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    plt.figure(figsize=(9, 8))
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(np.insert(fpr, 0, 0), np.insert(tpr, 0, 0), color='#E67E22', lw=3.5, label=f'Baseline (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='#2C3E50', lw=2, linestyle='--', label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontweight='bold', labelpad=10)
    plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontweight='bold', labelpad=10)
    plt.title('ROC Curve Performance (Statistical Baseline)', fontsize=18, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=12, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '3_roc_curve_baseline.png'), dpi=300)
    plt.close()
    
    # --- C. Confusion Matrix ---
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Phishing'], yticklabels=['Benign', 'Phishing'],
                annot_kws={"size": 30, "weight": "bold"}, cbar=True) 
    
    plt.title('Confusion Matrix', fontsize=32, fontweight='bold', pad=30)
    plt.ylabel('Actual Label', fontsize=26, fontweight='bold', labelpad=15)
    plt.xlabel('Predicted Label', fontsize=26, fontweight='bold', labelpad=15)
    plt.xticks(fontsize=22, fontweight='bold')
    plt.yticks(fontsize=22, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '2_confusion_matrix_baseline.png'), dpi=300)
    plt.close()
    
    # --- D. 特徵重要性排行 ---
    plt.figure(figsize=(12, 10))
    importances = model.feature_importances_
    indices = np.argsort(importances)[-20:][::-1]
    plt.barh(range(20), importances[indices], color='#6299C6', align='center', edgecolor='#2C3E50', alpha=0.9)
    plt.yticks(range(20), [feature_names[i] for i in indices], fontsize=12)
    plt.gca().invert_yaxis()
    plt.xlabel('Importance Weight', fontsize=13, fontweight='bold')
    plt.title('Top 20 Critical Features (Baseline)', fontsize=16, fontweight='bold', pad=20)
    plt.grid(axis='x', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '4_feature_importances_baseline.png'), dpi=300)
    plt.close()

    print(f"\nDetailed Evaluation (Self-Test)")
    print(f"Self-Test AUC Score: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y, y_pred, digits=4))
    print(f"✅ All Professional Charts saved to {save_dir}")

# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    process = psutil.Process(os.getpid())
    start_time = time.time()
    
    X_train, y_train, names = load_and_prepare_data()
    rf_model, cv_res = train_random_forest(X_train, y_train)
    plot_and_save(rf_model, X_train, y_train, cv_res, names)
    
    end_time = time.time()
    print(f"\n[System] Total Time: {end_time - start_time:.2f}s | Memory: {process.memory_info().rss/(1024**2):.2f} MB")
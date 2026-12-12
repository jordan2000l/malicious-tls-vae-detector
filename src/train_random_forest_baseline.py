# -*- coding: utf-8 -*-
import os

# ===================================================================
# 核心修正：解決 libiomp5md.dll 重複初始化導致的執行錯誤
# ===================================================================
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import time
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, matthews_corrcoef, roc_curve, auc, make_scorer
)

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 數據加載與準備
# ============================================================
def load_and_prepare_data(csv_path='golden_hybrid_100_features.csv'):
    print("=" * 60)
    print("Loading Data (CONSTRAINED BASELINE VERSION)")
    print("=" * 60)
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ 嚴重錯誤：找不到 '{csv_path}' 檔案！")
        sys.exit(1)
        
    # 定義元數據欄位
    metadata_cols = [
        'filename', 'primary_domain', 'all_san_domains', 'source_folder',
        '_subject_common_name', '_has_wildcard_san', 'true_label', 
        'pub_key_algorithm', 'chain_pub_key_algorithm', 'signature_algorithm_name', 
        'chain_signature_algorithm', 'merge_key'
    ]
    target_col = 'label'
    
    # 強制排除 VAE 相關特徵 (確保數據回歸 Baseline 的 0.966)
    feature_cols = [col for col in df.columns 
                    if col not in metadata_cols + [target_col]
                    and not col.startswith('reconstruction_error') 
                    and not col.startswith('z_')]
    
    X = df[feature_cols].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)
    y = df[target_col].values
    
    return X, y, feature_cols

# ============================================================
# 2. 可視化 (★ 字體規格同步：36 / 30 / 26 ★)
# ============================================================
def plot_results(cv_results, eval_results, y, feature_importances, feature_names, save_dir='random_forest_results_HYBRID/'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # ★ 核心修正：極致特大規格 (與 VAE 圖表同步) ★
    FONT_TITLE = 36
    FONT_LABEL = 30
    FONT_TICK = 26
    FONT_LEGEND = 28

    # 1. 交叉驗證結果
    plt.figure(figsize=(16, 12))
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'mcc']
    means = [np.mean(cv_results[m]) for m in metrics]
    stds = [np.std(cv_results[m]) for m in metrics]
    
    plt.bar(np.arange(len(metrics)), means, yerr=stds, capsize=10, alpha=0.7, color='steelblue')
    plt.xticks(np.arange(len(metrics)), [m.upper() for m in metrics], rotation=45, fontsize=FONT_TICK)
    plt.yticks(fontsize=FONT_TICK)
    plt.ylabel('Score', fontsize=FONT_LABEL, fontweight='bold', labelpad=20)
    plt.title('Cross-Validation Results (5-Fold)', fontsize=FONT_TITLE, fontweight='bold', pad=40)
    plt.ylim([0.7, 1.05])
    plt.grid(True, alpha=0.3, axis='y')
    for i, mean in enumerate(means):
        plt.text(i, mean + 0.01, f'{mean:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}1_cross_validation_results_CERT_ONLY.png', dpi=300)
    plt.close()

    # 2. 混淆矩陣
    plt.figure(figsize=(12, 10))
    sns.heatmap(eval_results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Phishing'], yticklabels=['Benign', 'Phishing'],
                annot_kws={"size": 28, "weight": "bold"})
    plt.ylabel('Actual Label', fontsize=FONT_LABEL, fontweight='bold', labelpad=20)
    plt.xlabel('Predicted Label', fontsize=FONT_LABEL, fontweight='bold', labelpad=20)
    plt.xticks(fontsize=FONT_TICK); plt.yticks(fontsize=FONT_TICK)
    plt.title('Confusion Matrix Analysis', fontsize=FONT_TITLE, fontweight='bold', pad=40)
    plt.tight_layout()
    plt.savefig(f'{save_dir}2_confusion_matrix_CERT_ONLY.png', dpi=300)
    plt.close()

    # 3. ROC 曲線 (線條粗細 2.5)
    plt.figure(figsize=(14, 13))
    fpr, tpr, _ = roc_curve(y, eval_results['y_pred_proba'])
    roc_auc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc_val:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate', fontsize=FONT_LABEL, fontweight='bold', labelpad=20)
    plt.ylabel('True Positive Rate (Recall)', fontsize=FONT_LABEL, fontweight='bold', labelpad=20)
    plt.xticks(fontsize=FONT_TICK); plt.yticks(fontsize=FONT_TICK)
    plt.title('ROC Curve Analysis', fontsize=FONT_TITLE, fontweight='bold', pad=40)
    plt.legend(loc="lower right", fontsize=FONT_LEGEND, shadow=True, borderpad=1)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'{save_dir}3_roc_curve_CERT_ONLY.png', dpi=300)
    plt.close()

# ============================================================
# 3. 主程序執行邏輯
# ============================================================
def main():
    process = psutil.Process(os.getpid())
    start_time = time.time()
    
    print("=" * 60)
    print("Random Forest Training - BASELINE PIPELINE")
    print("=" * 60)
    
    try:
        # 1. 加載數據
        X, y, feature_names = load_and_prepare_data()
        
        # 2. 訓練與交叉驗證
        rf_model = RandomForestClassifier(n_estimators=50, max_depth=10, min_samples_leaf=5, n_jobs=-1, random_state=42)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        cv_results_raw = cross_validate(rf_model, X, y, cv=cv, scoring=['accuracy','precision','recall','f1','roc_auc'])
        mcc_scores = cross_val_score(rf_model, X, y, cv=cv, scoring=make_scorer(matthews_corrcoef), n_jobs=-1)
        
        cv_results = {
            'accuracy': cv_results_raw['test_accuracy'], 'precision': cv_results_raw['test_precision'],
            'recall': cv_results_raw['test_recall'], 'f1': cv_results_raw['test_f1'],
            'auc': cv_results_raw['test_roc_auc'], 'mcc': mcc_scores
        }
        
        # 訓練全數據集用於評估
        rf_model.fit(X, y)
        eval_results = {
            'y_pred_proba': rf_model.predict_proba(X)[:, 1],
            'confusion_matrix': confusion_matrix(y, rf_model.predict(X))
        }
        
        # 3. 繪圖 (特大字體)
        plot_results(cv_results, eval_results, y, rf_model.feature_importances_, feature_names)
        
        # 4. 效能總結
        total_time = time.time() - start_time
        peak_memory_mb = process.memory_info().rss / (1024 * 1024)
        
        print("\n" + "=" * 60)
        print("Performance Summary:")
        print(f"Total Execution Time: {total_time:.2f} seconds")
        print(f"Peak Memory Usage: {peak_memory_mb:.2f} MB")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
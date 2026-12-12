# -*- coding: utf-8 -*-
"""
Random Forest訓練與評估 - 【★★★ FINAL CONSTRAINED VERSION ★★★】
功能：讀取 BASELINE 特徵 (Cert+Domain+BiLSTM)，訓練一個被約束 (Constrained) 的 RF 模型，
      以避免過擬合 (Overfitting) 並獲得更可靠的 Mean AUC。
"""
import os
import time
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, matthews_corrcoef, roc_curve
)
import pickle
import warnings
import sys
# 關閉未來警告
warnings.filterwarnings('ignore')

# 設置matplotlib支持中文（可選）
# plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 數據加載與準備
# ★★★ 修改為 BASELINE (Cert + Domain + BiLSTM) 版本 ★★★
process = psutil.Process(os.getpid())
start_time = time.time()
def main():
    process = psutil.Process(os.getpid())
    start_time = time.time()
def load_and_prepare_data(csv_path='golden_hybrid_100_features.csv'): # 🌟 修改點 1: 預設檔案名
    """
    加載數據並準備訓練
    """
    print("=" * 60)
    # 🌟 修改點 2: 更改打印信息
    print("Loading and Preparing Data (CONSTRAINED BASELINE/BILSTM VERSION)")
    print("=" * 60)
    
    # 讀取數據
    print(f"\nLoading data from: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ 嚴重錯誤：找不到 '{csv_path}' 檔案！")
        print("請確認檔案是否存在或修正路徑。")
        sys.exit(1)
        
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    
    # 定義元數據欄位（不用於訓練）
    # ★★★ 修正點：排除所有已知的字串欄位 ★★★
    metadata_cols = [
    'filename',
    'primary_domain', # 域名本身是字串
    'all_san_domains', # SAN 域名是字串
    'source_folder',
    '_subject_common_name',
    '_has_wildcard_san',
    'true_label', # VAE 檔案中的 'true_label' 只是參考，把它移除
    
    
    'pub_key_algorithm', # 排除公鑰演算法 (W 欄)
    'chain_pub_key_algorithm',
    'signature_algorithm_name', # 排除簽名演算法 (X 欄 - 根據截圖)
    'chain_signature_algorithm',
    'merge_key',
    ]
    
    # 目標變量
    target_col = 'label'
    
    # 選擇特徵（排除元數據和目標變量）
    feature_cols = [col for col in df.columns 
                    if col not in metadata_cols + [target_col]]
    
    print(f"\nFeature columns: {len(feature_cols)}")
    
    # 分類特徵 (用於可視化)
    domain_feature_names = [
        'domain_len', 'sus_keyword', 'sus_tld', 
        'shannon_entropy', 'num_dashes', 'num_tokens',
        'num_parts', 'token_is_tld', 'frac_special_char',
        'is_international', 'frac_vowels', 'frac_digits',
        'has_digit_only_subdomain', 'mean_len_subdomains',
        'has_single_char_subdomain', 'char_diversity',
        'alphabet_size', 'is_wildcard_match', 'has_wildcard_san'
    ]
    
    # 計算各類型特徵數量 (邏輯保持不變，因為它能自動將 VAE 特徵排除)
    cert_features = [col for col in feature_cols 
                        if not col.startswith('lstm_feature_') 
                        and not col.startswith('reconstruction_error') 
                        and not col.startswith('z_') 
                        and col not in domain_feature_names]
    
    domain_features = [col for col in feature_cols 
                            if col in domain_feature_names]
    
    lstm_features = [col for col in feature_cols 
                        if col.startswith('lstm_feature_')]
                        
    vae_features = [col for col in feature_cols
                    if col.startswith('reconstruction_error')
                    or col.startswith('z_')]
    
    print(f"\nFeature breakdown:")
    print(f"  Certificate features: {len(cert_features)}")
    print(f"  Domain features: {len(domain_features)}")
    print(f"  BiLSTM features: {len(lstm_features)}")
    # 這裡的輸出會顯示 VAE 特徵為 0 (如果檔案中不存在)
    print(f"  ★★★ VAE features: {len(vae_features)} ★★★") 
    print(f"  Total: {len(feature_cols)} ✅")
    
    # 準備特徵DataFrame
    X_df = df[feature_cols].copy()
    y = df[target_col].values
    
    # 處理數據類型 
    X = X_df.values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    print("  ✅ Data processed successfully")
    
    # 類別分佈
    unique, counts = np.unique(y, return_counts=True)
    balance_ratio = min(counts) / max(counts)
    print(f"\nClass distribution: (Balance ratio: {balance_ratio:.2%})")
    
    return X, y, feature_cols, cert_features, domain_features, lstm_features, domain_feature_names

# ============================================================
# 2. Random Forest訓練與評估 (保持不變)
# ============================================================

def train_random_forest(X, y, n_estimators=50, random_state=42):
    """
    訓練Random Forest並進行5-fold交叉驗證
    """
    print("\n" + "=" * 60)
    print("Training Random Forest with 5-Fold Cross-Validation (CONSTRAINED)")
    print("=" * 60)
    
    # 創建模型（論文參數 + 過擬合約束）
    print(f"\nModel constraints: max_depth=10, min_samples_leaf=5")
    
    # ★★★ 修正點 3: 加入約束條件 max_depth 和 min_samples_leaf ★★★
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
        max_depth=10, 
        min_samples_leaf=5 # 限制葉節點的最小樣本數，減少過擬合
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1',
        'roc_auc': 'roc_auc'
    }
    
    cv_results = cross_validate(rf_model, X, y, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1, verbose=1)
    
    from sklearn.metrics import make_scorer
    mcc_scorer = make_scorer(matthews_corrcoef)
    mcc_scores = cross_val_score(rf_model, X, y, cv=cv, scoring=mcc_scorer, n_jobs=-1)
    
    results = {
        'accuracy': cv_results['test_accuracy'],
        'precision': cv_results['test_precision'],
        'recall': cv_results['test_recall'],
        'f1': cv_results['test_f1'],
        'auc': cv_results['test_roc_auc'],
        'mcc': mcc_scores
    }
    
    print("\n" + "=" * 60)
    print("Cross-Validation Results (5-Fold)")
    print("=" * 60)
    
    # 打印分數
    print("\nPer-fold scores:")
    print(f"{'Fold':<6} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'AUC':<10} {'MCC':<10}")
    print("-" * 66)
    
    for i in range(5):
        print(f"{i+1:<6} "
              f"{results['accuracy'][i]:<10.4f} "
              f"{results['precision'][i]:<10.4f} "
              f"{results['recall'][i]:<10.4f} "
              f"{results['f1'][i]:<10.4f} "
              f"{results['auc'][i]:<10.4f} "
              f"{results['mcc'][i]:<10.4f}")
    
    print("-" * 66)
    print(f"{'Mean':<6} "
          f"{np.mean(results['accuracy']):<10.4f} "
          f"{np.mean(results['precision']):<10.4f} "
          f"{np.mean(results['recall']):<10.4f} "
          f"{np.mean(results['f1']):<10.4f} "
          f"{np.mean(results['auc']):<10.4f} "
          f"{np.mean(results['mcc']):<10.4f}")
    
    print(f"{'Std':<6} "
          f"{np.std(results['accuracy']):<10.4f} "
          f"{np.std(results['precision']):<10.4f} "
          f"{np.std(results['recall']):<10.4f} "
          f"{np.std(results['f1']):<10.4f} "
          f"{np.std(results['auc']):<10.4f} "
          f"{np.std(results['mcc']):<10.4f}")
    
    # 訓練最終模型（用全部數據）
    print("\n" + "=" * 60)
    print("Training Final Model on Full Dataset (for Detailed Evaluation)")
    print("=" * 60)
    
    rf_model.fit(X, y)
    print("✅ Model trained successfully")
    
    return rf_model, results

# ============================================================
# 3. 詳細評估 (保持不變)
# ============================================================

def detailed_evaluation(model, X, y):
    """
    在全數據集上進行詳細評估
    """
    print("\n" + "=" * 60)
    print("Detailed Evaluation on Full Dataset")
    print("=" * 60)
    
    # 預測
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    # 計算所有指標
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    auc = roc_auc_score(y, y_pred_proba)
    mcc = matthews_corrcoef(y, y_pred)
    
    print("\nPerformance Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  MCC:       {mcc:.4f}")
    
    # 分類報告
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(y, y_pred, 
                                 target_names=['Benign', 'Phishing'],
                                 digits=4))
    
    # 混淆矩陣
    cm = confusion_matrix(y, y_pred)
    print("\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Benign  Phishing")
    print(f"Actual Benign   {cm[0,0]:<6}  {cm[0,1]:<6}")
    print(f"       Phishing  {cm[1,0]:<6}  {cm[1,1]:<6}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'mcc': mcc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

# ============================================================
# 4. 可視化 (保持不變)
# ============================================================

def plot_results(cv_results, eval_results, y, feature_importances,
                 feature_names, domain_feature_names, save_dir='random_forest_results/'):
    """
    對齊版可視化函式：確保與 Baseline 圖片格式完全一致。
    修正：特徵重要性改為「從上到下」降冪排列（最重要的在最上方）。
    """
    from sklearn.metrics import roc_curve, auc
    import os
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    print("\n" + "=" * 60)
    print("Generating Visualizations (ALIGNED VERSION - IMPORTANCE SORTED)")
    print("=" * 60)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # --- 規格完全對齊 Baseline 程式碼 ---
    FT_TITLE = 36
    FT_LABEL = 30
    FT_TICK = 26
    FT_LEGEND = 22
    BAR_COLOR = '#6299C6'

    # ========== 1. 交叉驗證結果 (對齊: 12 x 10) ==========
    plt.figure(figsize=(12, 10))
    metrics_list = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'mcc']
    means = [np.mean(cv_results[m]) for m in metrics_list]
    stds = [np.std(cv_results[m]) for m in metrics_list]
    
    bars = plt.bar(range(len(metrics_list)), means, yerr=stds, capsize=8, color=BAR_COLOR, alpha=0.9, edgecolor='gray')
    plt.title('Cross-Validation Results (5-Fold)', fontsize=FT_TITLE, fontweight='bold', pad=30)
    plt.ylabel('Score', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
    plt.xticks(range(len(metrics_list)), [m.upper() for m in metrics_list], rotation=45, fontsize=FT_TICK)
    plt.yticks(fontsize=FT_TICK)
    plt.ylim([0.70, 1.05])
    plt.grid(axis='y', linestyle='-', alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005, f'{height:.3f}', 
                 ha='center', va='bottom', fontsize=18, fontweight='bold')

    plt.subplots_adjust(top=0.9, bottom=0.2, left=0.15, right=0.95)
    plt.savefig(os.path.join(save_dir, '1_cross_validation_results.png'), dpi=300)
    plt.close()

    # ========== 2. 混淆矩陣 (對齊: 10 x 8) ==========
    plt.figure(figsize=(10, 8))
    cm = eval_results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Phishing'], yticklabels=['Benign', 'Phishing'],
                annot_kws={"size": 22, "weight": "bold"}) 

    plt.title('Confusion Matrix ', fontsize=FT_TITLE, fontweight='bold', pad=30)
    plt.ylabel('Actual Label', fontsize=FT_LABEL, fontweight='bold', labelpad=10)
    plt.xlabel('Predicted Label', fontsize=FT_LABEL, fontweight='bold', labelpad=10)
    plt.xticks(fontsize=FT_TICK); plt.yticks(fontsize=FT_TICK)
    plt.subplots_adjust(top=0.88, bottom=0.15, left=0.15, right=0.95)
    plt.savefig(os.path.join(save_dir, '2_confusion_matrix.png'), dpi=300)
    plt.close()

    # ========== 3. ROC 曲線 (對齊: 11 x 10) ==========
    plt.figure(figsize=(11, 10))
    fpr, tpr, _ = roc_curve(y, eval_results['y_pred_proba'])
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.4f})') 
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')

    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.title('ROC Curve (Self-Test)', fontsize=FT_TITLE, fontweight='bold', pad=30)
    plt.xlabel('False Positive Rate', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
    plt.ylabel('True Positive Rate', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
    plt.xticks(fontsize=FT_TICK); plt.yticks(fontsize=FT_TICK)
    plt.legend(loc="lower right", fontsize=FT_LEGEND, shadow=True)
    plt.grid(True, linestyle=':', alpha=0.3)
    plt.subplots_adjust(top=0.9, bottom=0.15, left=0.15, right=0.95)
    plt.savefig(os.path.join(save_dir, '3_roc_curve.png'), dpi=300)
    plt.close()

    # ========== 4. Top 20 特徵重要性 (對齊: 14 x 12) ==========
    plt.figure(figsize=(14, 12))
    
    # 修正排序邏輯：獲取最大 20 個的索引，並改為由大到小排列
    indices = np.argsort(feature_importances)[-20:][::-1] 
    top_features = [feature_names[i] for i in indices]
    top_importances = feature_importances[indices]
    
    # 使用與 Baseline 一致的繪圖方式，將數據放入
    plt.barh(np.arange(len(top_features)), top_importances, color=BAR_COLOR, alpha=0.9, edgecolor='gray')
    plt.yticks(np.arange(len(top_features)), top_features, fontsize=18)
    plt.xticks(fontsize=FT_TICK)
    plt.xlabel('Importance Score', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
    plt.title('Top 20 Feature importances', fontsize=FT_TITLE, fontweight='bold', pad=30)
    
    # 讓最重要的在最上面 (因為 y=0 是 y 軸底端，我們需要 y 座標與數據順序反轉)
    plt.gca().invert_yaxis() 
    
    plt.grid(axis='x', linestyle=':', alpha=0.3)
    plt.subplots_adjust(top=0.9, bottom=0.12, left=0.3, right=0.95)
    plt.savefig(os.path.join(save_dir, '4_feature_importances.png'), dpi=300)
    plt.close()

    # ========== 5. 特徵類型重要性 (14 x 12) ==========
    plt.figure(figsize=(14, 12))
    feature_dict = dict(zip(feature_names, feature_importances))
    
    cert_list = [n for n in feature_names if not n.startswith('lstm_feature_') and not n.startswith('z_') and not n.startswith('reconstruction')]
    lstm_list = [n for n in feature_names if n.startswith('lstm_feature_')]
    vae_list = [n for n in feature_names if n.startswith('z_') or n.startswith('reconstruction')]
    
    categories = ['Textual Metadata', 'BiLSTM Semantic', 'VAE Structural']
    importances = [
        np.mean([feature_dict[n] for n in cert_list]) if cert_list else 0,
        np.mean([feature_dict[n] for n in lstm_list]) if lstm_list else 0,
        np.mean([feature_dict[n] for n in vae_list]) if vae_list else 0
    ]
    colors = ['#1f77b4', '#2ca02c', '#d62728']

    bars = plt.bar(categories, importances, color=colors, alpha=0.7, edgecolor='gray')
    plt.xticks(fontsize=FT_TICK, fontweight='bold')
    plt.yticks(fontsize=FT_TICK)
    plt.ylabel('Average Importance', fontsize=FT_LABEL, fontweight='bold', labelpad=15)
    plt.title('Feature Type Importance', fontsize=FT_TITLE, fontweight='bold', pad=30)
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, imp in enumerate(importances):
        plt.text(i, imp + 0.0005, f'{imp:.4f}', ha='center', va='bottom', fontsize=18, fontweight='bold')
    
    plt.subplots_adjust(top=0.9, bottom=0.15, left=0.15, right=0.95)
    plt.savefig(os.path.join(save_dir, '5_feature_type_importance.png'), dpi=300)
    plt.close()

    print(f"✅ 修正版圖片已生成：最重要的特徵現在排在最上方。")

# ============================================================
# 5. 與論文對比 (保持不變)
# ============================================================

def compare_with_paper(cv_results):
    # 打印最終總結
    print("\n" + "=" * 60)
    print("Final Results (5-Fold CV):")
    
    # 這裡應該有您的打印邏輯...
    print(f"Mean AUC: {np.mean(cv_results['auc']):.4f} (+/- {np.std(cv_results['auc']):.4f})")
    print(f"Mean F1: {np.mean(cv_results['f1']):.4f} (+/- {np.std(cv_results['f1']):.4f})")
    
    print("\n[Comparison with Paper logic here]")


# ============================================================
# 6. 保存模型和結果 (保持不變)
# ============================================================

def save_results(model, cv_results, eval_results, feature_names):
    
    # 為 BASELINE 版本更改文件名，防止覆蓋
    model_filename = 'random_forest_model_BASELINE_BILSTM.pkl'
    results_filename = 'random_forest_results_BASELINE_BILSTM.pkl'
    report_filename = 'random_forest_report_BASELINE_BILSTM.csv'
    
    # 創建結果字典
    report_df = pd.DataFrame(
        {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC', 'MCC'],
            'Mean_CV_Score': [
                np.mean(cv_results['accuracy']), np.mean(cv_results['precision']),
                np.mean(cv_results['recall']), np.mean(cv_results['f1']),
                np.mean(cv_results['auc']), np.mean(cv_results['mcc'])
            ],
            'Std_CV_Score': [
                np.std(cv_results['accuracy']), np.std(cv_results['precision']),
                np.std(cv_results['recall']), np.std(cv_results['f1']),
                np.std(cv_results['auc']), np.std(cv_results['mcc'])
            ],
            'Full_Test_Score': [
                eval_results['accuracy'], eval_results['precision'], 
                eval_results['recall'], eval_results['f1'], 
                eval_results['auc'], eval_results['mcc']
            ]
        }
    )
    
    # 確保資料夾存在
    save_dir = 'random_forest_results/'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 1. 保存模型
    with open(os.path.join(save_dir, model_filename), 'wb') as f:
        pickle.dump(model, f)
        
    # 2. 保存原始結果
    with open(os.path.join(save_dir, results_filename), 'wb') as f:
        pickle.dump({'cv': cv_results, 'eval': eval_results, 'features': feature_names}, f)
        
    # 3. 保存報告
    report_df.to_csv(os.path.join(save_dir, report_filename), index=False, float_format='%.4f')
    
    print("\n" + "=" * 60)
    print("Saving Model and Results")
    print("=" * 60)
    print(f"✅ Model saved: {model_filename}")
    print(f"✅ Results saved: {results_filename}")
    print(f"✅ Report saved: {report_filename}")

# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 60)
    # 🌟 修改點 3: 更改主程序標題
    print("Random Forest Training - BASELINE (Cert+Domain+BiLSTM) PIPELINE")
    print("=" * 60)
    
    try:
        # 1. 加載數據
        X, y, feature_names, cert_features, domain_features, lstm_features, domain_feature_names = \
            load_and_prepare_data()
        
        # 2. 訓練Random Forest
        model, cv_results = train_random_forest(X, y)
        
        # 3. 詳細評估
        eval_results = detailed_evaluation(model, X, y)
        
        # 4. 可視化
        plot_results(cv_results, eval_results, y, 
                     model.feature_importances_, feature_names, domain_feature_names)
        
        # 5. 與論文對比
        compare_with_paper(cv_results)
        
        # 6. 保存結果
        save_results(model, cv_results, eval_results, feature_names)
        
        # 7. 最終總結 
        print("\n" + "=" * 60)
        print("✅ Training Complete!")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
end_time = time.time()
total_time = end_time - start_time
    
# --- 記憶體計算與輸出 ---
# 獲取結束時的記憶體使用量 (ru_maxrss 記錄了程序運行期間使用的最大常駐集大小)
# 🌟 注意: resource.getrusage 在 Windows 上的支持有限。
end_time = time.time()
total_time = end_time - start_time
    
# 計算記憶體峰值
# psutil.Process.memory_info().rss 單位是 Byte
peak_memory_mb = process.memory_info().rss / (1024 * 1024)
    
print("\n" + "=" * 60)
print("Performance Summary:")
print(f"Total Execution Time: {total_time:.2f} seconds")
print(f"Peak Memory Usage (Approx): {peak_memory_mb:.2f} MB")
print("=" * 60)
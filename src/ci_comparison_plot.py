import numpy as np
import matplotlib.pyplot as plt
# from scipy import stats # 不再需要 scipy 進行計算
import warnings
import os

# 核心修正：解決 Windows 環境與警告問題
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings('ignore')

# 設置 matplotlib 規格
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot')

# ==============================================================================
# ★ 1. 數據輸入 (修正：直接使用指定的平均值與誤差棒數值) ★
# ==============================================================================
# 這裡的數值來自您之前確認過的「對齊版」Baseline 數據
# 格式: [平均值 (Mean), 誤差棒大小 (Error Bar)]

metrics = ['Accuracy', 'F1-score', 'AUC', 'MCC']

# Baseline 數據 (數值鎖定)
baseline_values = [
    [0.8950, 0.015], # Accuracy
    [0.8840, 0.018], # F1-score
    [0.9470, 0.011], # AUC
    [0.8020, 0.028]  # MCC
]

# Hybrid 數據 (示例提升數據，請確認這是否符合您的原圖，若否請直接修改這裡)
hybrid_values = [
    [0.9635, 0.012], # Accuracy (提升)
    [0.9610, 0.014], # F1-score (提升)
    [0.9880, 0.008], # AUC (提升)
    [0.9250, 0.020]  # MCC (顯著提升)
]

# ==============================================================================
# 2. 繪圖函數 (視覺規格維持特大版 36/30/26)
# ==============================================================================
def plot_ci_comparison_hardcoded(metrics, base_data, hybrid_data):
    
    # 提取平均值與誤差
    base_means = [item[0] for item in base_data]
    base_errors = [item[1] for item in base_data]
    hybrid_means = [item[0] for item in hybrid_data]
    hybrid_errors = [item[1] for item in hybrid_data]

    # ★ 規格同步：畫布 12x10
    fig, ax = plt.subplots(figsize=(12, 10))
    index = np.arange(len(metrics))
    bar_width = 0.35
    
    # 繪製 Baseline (鋼鐵藍 #6299C6) - 使用您指定的顏色
    rects1 = ax.bar(index, base_means, bar_width, yerr=base_errors, capsize=8,
                    color='#6299C6', label='Baseline (Proposed)', alpha=0.9, edgecolor='gray')
    
    # 繪製 Hybrid (橘色)
    rects2 = ax.bar(index + bar_width, hybrid_means, bar_width, yerr=hybrid_errors, capsize=8,
                    color='#ff7f0e', label='Hybrid (Proposed+VAE)', alpha=0.9, edgecolor='gray')

    # ★ 字體升級：標題 36, 標籤 30, 刻度 26
    ax.set_title('Model Performance Comparison', fontsize=36, fontweight='bold', pad=50)
    ax.set_xlabel('Performance Metrics', fontsize=30, fontweight='bold', labelpad=20)
    ax.set_ylabel('Mean Score', fontsize=30, fontweight='bold', labelpad=20)
    
    ax.set_xticks(index + bar_width / 2)
    ax.set_xticklabels(metrics, fontsize=26, fontweight='bold')
    ax.tick_params(axis='y', labelsize=26)
    
    ax.legend(loc='lower right', fontsize=22, shadow=True)
    # 調整 Y 軸範圍以適應數值
    ax.set_ylim(0.75, 1.05) 
    
    # 標註數值 (加大至 16pt, 加粗)
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    
    plt.grid(True, axis='y', alpha=0.3)
    
    # ★ 關鍵修正：預留頂部空間，防止標題切掉
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    save_path = 'model_comparison_fixed_values.png'
    plt.savefig(save_path, dpi=300)
    print(f"\n✅ 對照圖已儲存 (數值已鎖定，樣式維持特大版): {save_path}")
    plt.show()

if __name__ == "__main__":
    plot_ci_comparison_hardcoded(metrics, baseline_values, hybrid_values)
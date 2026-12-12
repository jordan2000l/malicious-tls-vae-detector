# Hybrid Malicious TLS/X.509 Certificate Detection via Certificate-to-Image Mapping and VAE

基於憑證影像映射（Certificate-to-Image Mapping）與變分自編碼器（Variational Autoencoder, VAE）之多模態惡意憑證與釣魚網站偵測框架。

## Overview | 專案簡介
隨著自動化憑證頒發機構（如 Let's Encrypt）普及，釣魚網站大量採用合法簽發的 DV（Domain Validated）憑證，導致惡意與良性憑證在傳統文字欄位上高度重疊（Feature Overlap），使純文字特徵模型面臨高漏報率（False Negatives）。

本專案提出一套 **98 維多模態混合偵測架構**：將 X.509 憑證中 30 個核心屬性映射為 `30 × 1280` 二維灰階結構影像，透過 PyTorch 建構之 **VAE** 提取 **21 維結構指紋**（20 維潛在空間向量 + 1 維 BCE 重建誤差），再與 **77 維文字與網域語意特徵**（含 32 維 Bi-LSTM 特徵）進行特徵融合，最後由 **Random Forest** 完成分類。

![System Architecture](assets/architecture.png)

## Key Results | 實驗成果 (5-Fold Stratified CV on 1,972 Balanced Certificates)
資料集整合自 **Censys**（良性憑證）與 **abuse.ch SSL Blacklist (SSLBL)**（惡意／殭屍網路 C2 憑證），共 1,972 筆平衡樣本：

| Model | Feature Dim | Accuracy | F1-Score | ROC-AUC | MCC | False Negatives (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Textual Baseline** | 77D | 0.8950 | 0.8845 | 0.9660 | 0.8021 | 172 |
| **Proposed Hybrid (Text + VAE)** | **98D** | **0.9640** | **0.9626** | **0.9980** | **0.9280** | **43 (-75%)** |

* **漏報率削減 75%**：漏抓之惡意釣魚憑證由 172 例大幅降至 43 例。
* **高特徵密度**：Gini Importance 分析顯示 VAE 結構特徵之平均重要性（`0.0255`）為傳統文字元數據的 2 倍以上。

![Model Comparison](assets/model_comparison_95_ci.png)
![Confusion Matrix](assets/confusion_matrix.png)
![ROC Curve](assets/roc_curve.png)
![Feature Importance](assets/feature_importance.png)

## Project Structure | 專案目錄結構
```text
malicious-tls-vae-detector/
├── assets/                             # 架構圖與實驗評估視覺化圖表
├── src/
│   ├── ALL_PEM_STRgraph.py             # X.509 (.pem) 憑證轉 30x1280 灰階影像映射演算法
│   ├── VAE_TRAIN.py                    # PyTorch VAE 訓練流程（含 KL 散度穩定化與梯度裁剪）
│   ├── vae_loadmodel.py                # 載入預訓練 VAE 並評估重建誤差分佈
│   ├── extract_vae_features.py         # 萃取 20 維潛在向量 (z) 與 1 維 BCE 重建誤差
│   ├── merge_features.py               # 融合 77 維文字語意特徵與 21 維 VAE 結構指紋 (共 98 維)
│   ├── create_split.py                 # 資料集訓練／測試切分腳本
│   ├── train_random_forest_baseline.py # 77 維純文字基準模型訓練與驗證
│   ├── train_random_forest.py          # 98 維多模態混合模型 5-Fold 交叉驗證與特徵重要性分析
│   ├── random_forest_final.py          # 最終混合模型評估輸出
│   ├── comparision_baseline.py         # Baseline vs. Hybrid 效能與混淆矩陣對比
│   ├── ci_comparison_plot.py           # 95% 信賴區間效能比較繪圖
│   └── roc_curve.py                    # ROC 曲線與 AUC 評估腳本
└── requirements.txt                    # Python 套件相依清單
```

## Environment & Dependencies | 開發環境
* Python 3.11
* PyTorch / Torchvision (VAE Representation Learning)
* TensorFlow / Keras (Bi-LSTM Domain Semantic Extraction)
* scikit-learn, pandas, NumPy, Matplotlib, Pillow

```bash
pip install -r requirements.txt
```

> **Note on Dataset**: 基於資安倫理與威脅情資來源規範，本儲存庫不直接公開原始惡意 `.pem` 憑證樣本；研究資料可透過 [Censys Search](https://search.censys.io/) 與 [abuse.ch SSLBL](https://sslbl.abuse.ch/) 依 SHA-256 指紋取得。

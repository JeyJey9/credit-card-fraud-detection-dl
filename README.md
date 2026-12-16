# Credit Card Fraud Detection Using Multi-Layer Perceptrons

**Course:** Advanced Artificial Intelligence and Machine Learning Research (AAIMR)  
**Professor:** Prof. Dr. Costin Bădică  
**Project:** Research Project #1 (Section 2.1 - Multi-Layer Perceptron: Credit Card Fraud Detection)  
**Student:** George-Cătălin Rece  
**GitHub Repository:** https://github.com/JeyJey9/credit-card-fraud-detection-dl  
**Jupyter Notebook (GitHub):** https://github.com/JeyJey9/credit-card-fraud-detection-dl/blob/main/Credit_Card_Fraud_Detection_DL.ipynb  
**Jupyter Notebook (Google Colab):** https://colab.research.google.com/github/JeyJey9/credit-card-fraud-detection-dl/blob/main/Credit_Card_Fraud_Detection_DL.ipynb  

## Overview

This repository contains the experimental pipeline, computational notebook, technical report, presentation slides, and interactive dashboard for Research Project #1 (Credit Card Fraud Detection).

The project addresses binary classification on the strongly imbalanced ULB Credit Card Fraud dataset ($284,807$ transactions, $492$ frauds, or $0.1727\%$).

### Core Pipeline (V1)
1. **Imbalance-aware loss functions**: Baseline MLP (BCE), Cost-Sensitive Weighted BCE ($w_+ = 24.05$), and Binary Focal Loss ($\alpha=0.75, \gamma=2.0$) with prior bias initialization ($b_0 = -6.36$).
2. **Automated hyperparameter tuning (Extension 2)**: 20-trial Optuna TPE search over hidden layer sizes, activation (`ReLU`, `GELU`, `SiLU`), dropout, learning rate, weight decay, and Focal Loss $(\alpha, \gamma)$.
3. **Gradient Boosting comparison (Extension 3)**: Benchmarking against an `XGBoost` classifier on identical stratified splits.
4. **Explainable AI with SHAP (Extension 1)**: Global and local feature attributions on the tuned MLP using `shap.GradientExplainer`.
5. **Interactive Web Dashboard**: Streamlit app (`app.py`) for transaction inspection and threshold simulation.

### V2 Research Extensions (December 2026)
1. **Tabular ResNet & Hybrid Ensemble**: Added a pre-activation Residual Network (`TabularResNet` with skip connections and `LayerNorm`) and a calibrated `Hybrid Ensemble (Optuna Focal MLP + XGBoost)`.
2. **Chronological (Temporal) Split Evaluation**: Evaluated concept drift by training strictly on the first 36.9 hours and testing on the final 6 hours (42h–48h).
3. **5-Fold Stratified Cross-Validation & Significance Testing**: Multi-fold evaluation (`mean ± std`) across 6 models with leak-free scaling inside each fold, paired t-tests, and exact McNemar's tests.
4. **Cost-Sensitive Financial Evaluation (EUR)**: Modeled bank operational loss in Euros (missed fraud = transaction `Amount`, false alert = €10 operational cost) with sensitivity analysis over €1–€50.
5. **Probability Calibration Analysis**: Reliability diagrams, Expected Calibration Error (ECE), Brier score, and post-hoc affine logit scaling `(T, b)`.
6. **Cross-Model SHAP Alignment & Error Complementarity**: Compared `Optuna Focal MLP` (`GradientExplainer`) vs. `XGBoost` (`TreeExplainer`) rankings ($\rho = 0.565$) and analyzed exact fraud disagreements.

## Project Structure

```text
├── data/
│   └── creditcard.csv                                  # ULB dataset (auto-downloaded via src/download_data.py)
├── src/
│   ├── download_data.py                                # Downloads and verifies creditcard.csv
│   ├── data_utils.py                                   # Stratified & temporal splits, RobustScaler, FastTensorDataLoader
│   ├── losses.py                                       # BinaryFocalLoss implementation
│   ├── models.py                                       # FraudMLP and TabularResNet architectures
│   ├── train_eval.py                                   # Training loop, PR-AUC early stopping, metrics
│   ├── v2_analysis.py                                  # Calibration, financial cost (EUR), ensemble, significance tests
│   └── plotting.py                                     # Generates all 14 figures (fig1 - fig14) at 300 DPI
├── figures/                                            # Generated plots (fig1 - fig14)
├── results/                                            # CSV and JSON experiment logs (V1 & V2)
├── models/                                             # Saved model checkpoints (.pt, .json, .joblib)
├── run_experiments.py                                  # V1 baseline + Optuna + XGBoost + SHAP pipeline
├── run_v2_experiments.py                               # V2 extensions (ResNet, Ensemble, Temporal, 5-Fold CV, EUR, Calibration, Cross-SHAP)
├── app.py                                              # Interactive Streamlit dashboard (V2)
├── Credit_Card_Fraud_Detection_DL.ipynb                # Self-contained Jupyter / Google Colab Notebook
├── Technical_Report_Credit_Card_Fraud_Detection.pdf    # Technical Report (PDF)
├── Technical_Report_Credit_Card_Fraud_Detection.docx   # Technical Report (Word)
├── Presentation_Credit_Card_Fraud_Detection.pptx       # Oral Presentation slides (PPTX)
└── requirements.txt                                    # Python dependencies
```

## Results Summary

### 1. Held-Out Stratified Test Set (42,722 Transactions, 74 Frauds)

| Model | Val PR-AUC | Test PR-AUC | Test F1 ($\tau^*$) | Precision | Recall | MCC | TP / FP / FN | Financial Loss (€10/FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline MLP (BCE)** | 0.8698 | 0.8408 | 0.7771 | 0.7349 | **0.8243** | 0.7779 | 61 / 22 / 13 | €2,050.72 (71.7% saved) |
| **Weighted MLP (Cost-Sensitive)** | 0.7867 | 0.7019 | 0.7746 | 0.8088 | 0.7432 | 0.7750 | 55 / 13 / 19 | €2,005.48 (72.4% saved) |
| **Focal Loss MLP ($\alpha=0.75, \gamma=2.0$)** | 0.8485 | 0.8268 | 0.7742 | 0.7407 | 0.8108 | 0.7746 | 60 / 21 / 14 | €2,041.72 (71.9% saved) |
| **Optuna Focal MLP** | 0.8798 | 0.8280 | **0.8286** | 0.8788 | 0.7838 | 0.8297 | 58 / 8 / 16 | **€1,913.72 (73.6% saved)** |
| **Tabular ResNet (Focal, V2)** | 0.8663 | 0.8307 | 0.7867 | 0.7763 | 0.7973 | 0.7864 | 59 / 17 / 15 | €2,013.11 (72.3% saved) |
| **XGBoost (Baseline)** | 0.8775 | 0.8422 | 0.8244 | 0.9474 | 0.7297 | **0.8312** | 54 / 3 / 20 | €2,317.64 (68.1% saved) |
| **Hybrid Ensemble (MLP+XGB, V2)** | **0.8862** | **0.8429** | 0.8217 | **0.9636** | 0.7162 | 0.8305 | 53 / **2** / 21 | €2,308.64 (68.2% saved) |

### 2. V2 Robustness: 5-Fold Stratified CV & Chronological Temporal Split

| Model | 5-Fold CV PR-AUC | 5-Fold CV F1 | Temporal Split PR-AUC | Temporal Split F1 | Temporal TP / FP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline MLP (BCE)** | 0.8409 ± 0.0318 | 0.8141 ± 0.0266 | **0.7715** | 0.7470 | 31 / 0 |
| **Focal Loss MLP** | 0.8297 ± 0.0357 | 0.8143 ± 0.0223 | 0.7691 | 0.7619 | 32 / 0 |
| **Optuna Focal MLP** | 0.8348 ± 0.0594 | 0.8124 ± 0.0625 | 0.7681 | 0.8085 | 38 / 4 |
| **Tabular ResNet (Focal)** | 0.8286 ± **0.0216** | 0.8113 ± 0.0384 | 0.7644 | 0.7619 | 32 / 0 |
| **XGBoost (Baseline)** | 0.8389 ± 0.0421 | 0.8402 ± 0.0305 | 0.7506 | 0.7872 | 37 / 5 |
| **Hybrid Ensemble (MLP+XGB)** | **0.8479 ± 0.0507** | **0.8506 ± 0.0330** | 0.7678 | **0.8444** | **38 / 0** |

## How to Run

1. **Install dependencies:**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. **Run the V1 baseline + tuning pipeline and V2 extensions:**
```bash
python run_experiments.py
python run_v2_experiments.py
```

3. **Open the Jupyter Notebook:**
```bash
jupyter lab Credit_Card_Fraud_Detection_DL.ipynb
```

4. **Start the interactive Streamlit dashboard:**
```bash
streamlit run app.py
```

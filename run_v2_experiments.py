"""
V2 Experimental Extensions Pipeline for Research Project #1: Credit Card Fraud Detection.

Builds directly on the V1 baseline results (`run_experiments.py`) and adds six research upgrades:
  1. Tabular ResNet (skip connections + LayerNorm + Focal Loss) & Hybrid Soft-Voting Ensemble (MLP + XGBoost)
  2. Chronological (Temporal) Split Evaluation (Concept Drift Check vs. Random Stratified Split)
  3. 5-Fold Stratified Cross-Validation (Mean +/- Std) + Paired Statistical Significance Tests
  4. Cost-Sensitive Financial Evaluation in Euros (FN = Transaction Amount, FP = Operational Cost)
  5. Probability Calibration Analysis (Reliability Diagrams, ECE, Brier Score, Logit Temperature Scaling)
  6. Cross-Model SHAP Comparison (Optuna MLP GradientExplainer vs. XGBoost TreeExplainer) + Error Analysis
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler

from src.download_data import ensure_dataset, CSV_PATH
from src.data_utils import (
    SEED,
    set_seed,
    load_and_preprocess_data,
    load_and_preprocess_temporal_data,
    create_fast_dataloaders,
)
from src.losses import BinaryFocalLoss
from src.models import FraudMLP, TabularResNet
from src.train_eval import (
    get_device,
    predict_dataloader,
    find_optimal_threshold,
    compute_metrics,
    train_mlp_model,
)
from src.v2_analysis import (
    evaluate_calibration,
    fit_ensemble_weight,
    compute_financial_metrics,
    find_cost_optimal_threshold,
    mcnemar_test,
    paired_cv_significance,
)
from src.plotting import (
    plot_pr_and_roc_curves,
    plot_confusion_matrices,
    plot_metric_comparison_bars,
    plot_temporal_vs_random,
    plot_kfold_cv_results,
    plot_financial_cost_analysis,
    plot_calibration_analysis,
    plot_shap_mlp_vs_xgb,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_v1_models(device: torch.device, prior_prob: float):
    """Loads saved V1 checkpoints so V2 experiments remain 100% consistent with V1 results."""
    m_bce = FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=prior_prob).to(device)
    m_bce.load_state_dict(torch.load(os.path.join(MODELS_DIR, "baseline_mlp_bce.pt"), map_location=device, weights_only=True))
    m_bce.eval()

    m_w = FraudMLP(30, [128, 64, 32], 0.30, "relu", True).to(device)
    m_w.load_state_dict(torch.load(os.path.join(MODELS_DIR, "weighted_mlp.pt"), map_location=device, weights_only=True))
    m_w.eval()

    m_fl = FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=prior_prob).to(device)
    m_fl.load_state_dict(torch.load(os.path.join(MODELS_DIR, "focal_loss_mlp.pt"), map_location=device, weights_only=True))
    m_fl.eval()

    opt_ckpt = torch.load(os.path.join(MODELS_DIR, "optuna_focal_mlp.pt"), map_location=device, weights_only=False)
    cfg = opt_ckpt["config"]
    m_opt = FraudMLP(
        cfg["input_dim"],
        cfg["hidden_dims"],
        cfg["dropout"],
        cfg["activation"],
        cfg["use_batchnorm"],
    ).to(device)
    m_opt.load_state_dict(opt_ckpt["state_dict"])
    m_opt.eval()

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(os.path.join(MODELS_DIR, "xgboost_model.json"))

    return m_bce, m_w, m_fl, m_opt, cfg, xgb_model


def main():
    t0 = time.time()
    set_seed(SEED)
    device = get_device()
    print(f"[V2] Running V2 experimental upgrades on device: {device}")

    csv_path = ensure_dataset(CSV_PATH)
    data = load_and_preprocess_data(csv_path, save_artifacts_dir=MODELS_DIR)
    df_raw = data["df_raw"]
    y_val = data["y_val"]
    y_test = data["y_test"]
    prior_prob = float(data["n_pos_train"]) / float(data["n_pos_train"] + data["n_neg_train"])
    pos_weight_val = float(np.sqrt(data["pos_weight"]))

    # Extract unscaled Euro Amounts for financial cost evaluation
    val_amounts = df_raw.loc[data["X_val_df"].index, "Amount"].values
    test_amounts = data["X_test_raw_df"]["Amount"].values

    train_loader, val_loader, test_loader = create_fast_dataloaders(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        batch_size=1024,
        seed=SEED,
    )

    with open(os.path.join(RESULTS_DIR, "all_metrics.json"), "r") as f:
        v1_metrics = json.load(f)
    with open(os.path.join(RESULTS_DIR, "optuna_summary.json"), "r") as f:
        optuna_sum = json.load(f)
    best_opt = optuna_sum["best_params"]

    m_bce, m_w, m_fl, m_opt, opt_cfg, xgb_model = load_v1_models(device, prior_prob)

    # Collect V1 validation and test probabilities
    crit_bce = nn.BCEWithLogitsLoss().to(device)
    crit_w = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device)).to(device)
    crit_fl = BinaryFocalLoss(alpha=0.75, gamma=2.0).to(device)
    crit_opt = BinaryFocalLoss(alpha=best_opt["focal_alpha"], gamma=best_opt["focal_gamma"]).to(device)

    val_probs = {}
    test_probs = {}
    val_metrics_all = dict(v1_metrics["validation"])
    test_metrics_all = dict(v1_metrics["test"])

    for name, mdl, crit in [
        ("Baseline MLP (BCE)", m_bce, crit_bce),
        ("Weighted MLP (Cost-Sensitive)", m_w, crit_w),
        ("Focal Loss MLP", m_fl, crit_fl),
        ("Optuna Focal MLP", m_opt, crit_opt),
    ]:
        _, _, vp = predict_dataloader(mdl, val_loader, crit, device)
        _, _, tp = predict_dataloader(mdl, test_loader, crit, device)
        val_probs[name] = vp
        test_probs[name] = tp

    val_probs["XGBoost (Baseline)"] = xgb_model.predict_proba(data["X_val"])[:, 1]
    test_probs["XGBoost (Baseline)"] = xgb_model.predict_proba(data["X_test"])[:, 1]

    # =========================================================================
    # V2 UPGRADE 1: Tabular ResNet (Focal Loss)
    # =========================================================================
    print("\n[V2 STEP 1] Training Tabular ResNet (3 Residual Blocks, LayerNorm, SiLU, Focal Loss)...")
    set_seed(SEED)
    model_res = TabularResNet(
        input_dim=30,
        hidden_dim=128,
        num_blocks=3,
        dropout=0.25,
        activation="silu",
        prior_prob=prior_prob,
    )
    model_res, hist_res = train_mlp_model(
        model_res,
        train_loader,
        val_loader,
        crit_opt,
        lr=1e-3,
        weight_decay=2.5e-4,
        epochs=32,
        patience=8,
        device=device,
        verbose=True,
    )
    _, _, val_probs_res = predict_dataloader(model_res, val_loader, crit_opt, device)
    _, _, test_probs_res = predict_dataloader(model_res, test_loader, crit_opt, device)
    thr_res, _ = find_optimal_threshold(y_val, val_probs_res)

    m_name_res = "Tabular ResNet (Focal)"
    val_probs[m_name_res] = val_probs_res
    test_probs[m_name_res] = test_probs_res
    val_metrics_all[m_name_res] = compute_metrics(y_val, val_probs_res, threshold=thr_res)
    test_metrics_all[m_name_res] = compute_metrics(y_test, test_probs_res, threshold=thr_res)
    test_metrics_all[m_name_res]["training_time_sec"] = hist_res["training_time_sec"]
    test_metrics_all[m_name_res]["best_epoch"] = hist_res["best_epoch"]

    torch.save(
        {
            "state_dict": model_res.state_dict(),
            "config": {
                "input_dim": 30,
                "hidden_dim": 128,
                "num_blocks": 3,
                "dropout": 0.25,
                "activation": "silu",
                "threshold": thr_res,
            },
        },
        os.path.join(MODELS_DIR, "tabular_resnet.pt"),
    )
    print(
        f"  -> Tabular ResNet Test PR-AUC: {test_metrics_all[m_name_res]['pr_auc']:.4f} | "
        f"Test F1: {test_metrics_all[m_name_res]['f1']:.4f} | "
        f"TP={test_metrics_all[m_name_res]['tp']}, FP={test_metrics_all[m_name_res]['fp']}"
    )

    # =========================================================================
    # V2 UPGRADE 2: Probability Calibration Analysis (ECE, Brier, NLL, Logit Scaling)
    # =========================================================================
    print("\n[V2 STEP 2] Running Probability Calibration Analysis across all 6 base models...")
    base_model_order = [
        "Baseline MLP (BCE)",
        "Weighted MLP (Cost-Sensitive)",
        "Focal Loss MLP",
        "Optuna Focal MLP",
        "Tabular ResNet (Focal)",
        "XGBoost (Baseline)",
    ]
    cal_results = {}
    cal_rows = []
    for name in base_model_order:
        res_c = evaluate_calibration(y_val, val_probs[name], y_test, test_probs[name], n_bins=15)
        cal_results[name] = res_c
        cal_rows.append({
            "Model": name,
            "Temperature_T": res_c["temperature"],
            "Logit_Bias_b": res_c["logit_bias"],
            "ECE_Before": res_c["ece_before"],
            "ECE_After": res_c["ece_after"],
            "Brier_Before": res_c["brier_before"],
            "Brier_After": res_c["brier_after"],
            "NLL_Before": res_c["nll_before"],
            "NLL_After": res_c["nll_after"],
        })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(os.path.join(RESULTS_DIR, "calibration_summary.csv"), index=False)
    print(cal_df[["Model", "ECE_Before", "ECE_After", "Brier_Before", "Brier_After", "Temperature_T"]].to_string(index=False))

    plot_calibration_analysis(
        y_test,
        {k: test_probs[k] for k in base_model_order},
        cal_results,
        os.path.join(FIGURES_DIR, "fig13_calibration_analysis.png"),
    )

    # =========================================================================
    # V2 UPGRADE 3: Hybrid Soft-Voting Ensemble (Calibrated Optuna MLP + XGBoost)
    # =========================================================================
    print("\n[V2 STEP 3] Building Hybrid Soft-Voting Ensemble (Calibrated Optuna MLP + XGBoost)...")
    val_mlp_cal = cal_results["Optuna Focal MLP"]["val_probs_cal"]
    test_mlp_cal = cal_results["Optuna Focal MLP"]["test_probs_cal"]
    val_xgb_cal = cal_results["XGBoost (Baseline)"]["val_probs_cal"]
    test_xgb_cal = cal_results["XGBoost (Baseline)"]["test_probs_cal"]

    ens_w, ens_val_pr = fit_ensemble_weight(y_val, val_mlp_cal, val_xgb_cal, grid_steps=19)
    val_probs_ens = ens_w * val_mlp_cal + (1.0 - ens_w) * val_xgb_cal
    test_probs_ens = ens_w * test_mlp_cal + (1.0 - ens_w) * test_xgb_cal
    thr_ens, _ = find_optimal_threshold(y_val, val_probs_ens)

    m_name_ens = "Hybrid Ensemble (MLP+XGB)"
    val_probs[m_name_ens] = val_probs_ens
    test_probs[m_name_ens] = test_probs_ens
    val_metrics_all[m_name_ens] = compute_metrics(y_val, val_probs_ens, threshold=thr_ens)
    test_metrics_all[m_name_ens] = compute_metrics(y_test, test_probs_ens, threshold=thr_ens)
    test_metrics_all[m_name_ens]["training_time_sec"] = (
        test_metrics_all["Optuna Focal MLP"]["training_time_sec"]
        + test_metrics_all["XGBoost (Baseline)"]["training_time_sec"]
    )
    test_metrics_all[m_name_ens]["best_epoch"] = 0
    print(
        f"  -> Ensemble Weight (MLP={ens_w:.2f}, XGB={1-ens_w:.2f}) | "
        f"Val PR-AUC: {ens_val_pr:.4f} | Test PR-AUC: {test_metrics_all[m_name_ens]['pr_auc']:.4f} | "
        f"Test F1: {test_metrics_all[m_name_ens]['f1']:.4f} | "
        f"TP={test_metrics_all[m_name_ens]['tp']}, FP={test_metrics_all[m_name_ens]['fp']}, FN={test_metrics_all[m_name_ens]['fn']}"
    )

    # Re-order full 7-model comparison and save updated summary + updated Figs 4, 5, 6
    full_model_order = base_model_order + [m_name_ens]
    ordered_test_metrics = {m: test_metrics_all[m] for m in full_model_order}
    ordered_val_metrics = {m: val_metrics_all[m] for m in full_model_order}
    ordered_test_probs = {m: test_probs[m] for m in full_model_order}

    summary_rows = []
    for m_name in full_model_order:
        tm = ordered_test_metrics[m_name]
        vm = ordered_val_metrics[m_name]
        summary_rows.append({
            "Model": m_name,
            "Val_PR_AUC": vm["pr_auc"],
            "Val_F1": vm["f1"],
            "Opt_Threshold": tm["threshold"],
            "Test_PR_AUC": tm["pr_auc"],
            "Test_ROC_AUC": tm["roc_auc"],
            "Test_F1": tm["f1"],
            "Test_Precision": tm["precision"],
            "Test_Recall": tm["recall"],
            "Test_MCC": tm["mcc"],
            "Test_Balanced_Acc": tm["balanced_accuracy"],
            "Test_F1_at_05": tm["f1_at_05"],
            "Test_Prec_at_05": tm["precision_at_05"],
            "Test_Rec_at_05": tm["recall_at_05"],
            "TP": tm["tp"],
            "FP": tm["fp"],
            "TN": tm["tn"],
            "FN": tm["fn"],
            "Training_Time_Sec": tm["training_time_sec"],
            "Best_Epoch_or_Iter": tm["best_epoch"],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison_summary.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "all_metrics.json"), "w") as f:
        json.dump({"validation": ordered_val_metrics, "test": ordered_test_metrics}, f, indent=2)

    plot_pr_and_roc_curves(y_test, ordered_test_probs, ordered_test_metrics, os.path.join(FIGURES_DIR, "fig4_pr_and_roc_curves.png"))
    plot_confusion_matrices(ordered_test_metrics, os.path.join(FIGURES_DIR, "fig5_confusion_matrices.png"))
    plot_metric_comparison_bars(ordered_test_metrics, os.path.join(FIGURES_DIR, "fig6_model_comparison_bars.png"))

    # Exact McNemar's tests on held-out test set
    mcnemar_results = {}
    pred_opt = (test_probs["Optuna Focal MLP"] >= ordered_test_metrics["Optuna Focal MLP"]["threshold"]).astype(int)
    pred_xgb = (test_probs["XGBoost (Baseline)"] >= ordered_test_metrics["XGBoost (Baseline)"]["threshold"]).astype(int)
    pred_ens = (test_probs[m_name_ens] >= ordered_test_metrics[m_name_ens]["threshold"]).astype(int)
    pred_base = (test_probs["Baseline MLP (BCE)"] >= ordered_test_metrics["Baseline MLP (BCE)"]["threshold"]).astype(int)
    mcnemar_results["Optuna_MLP_vs_Baseline_MLP"] = mcnemar_test(y_test, pred_opt, pred_base)
    mcnemar_results["Optuna_MLP_vs_XGBoost"] = mcnemar_test(y_test, pred_opt, pred_xgb)
    mcnemar_results["Ensemble_vs_Optuna_MLP"] = mcnemar_test(y_test, pred_ens, pred_opt)
    mcnemar_results["Ensemble_vs_XGBoost"] = mcnemar_test(y_test, pred_ens, pred_xgb)

    # =========================================================================
    # V2 UPGRADE 4: Cost-Sensitive Financial Evaluation (EUR)
    # =========================================================================
    print("\n[V2 STEP 4] Running Cost-Sensitive Financial Evaluation in EUR...")
    fin_rows = []
    fp_cost_grid = [1.0, 5.0, 10.0, 20.0, 35.0, 50.0]
    sensitivity_models = [
        "Baseline MLP (BCE)",
        "Focal Loss MLP",
        "Optuna Focal MLP",
        "Tabular ResNet (Focal)",
        "XGBoost (Baseline)",
        m_name_ens,
    ]
    sensitivity_data = {m: [] for m in sensitivity_models}

    for m_name in full_model_order:
        thr_f1 = ordered_test_metrics[m_name]["threshold"]
        fm_f1 = compute_financial_metrics(y_test, test_probs[m_name], test_amounts, thr_f1, fp_cost_eur=10.0)
        thr_cost, _ = find_cost_optimal_threshold(y_val, val_probs[m_name], val_amounts, fp_cost_eur=10.0)
        fm_cost = compute_financial_metrics(y_test, test_probs[m_name], test_amounts, thr_cost, fp_cost_eur=10.0)
        fin_rows.append({
            "Model": m_name,
            "No_Model_Loss_EUR": fm_f1["no_model_loss_eur"],
            "F1_Thr": thr_f1,
            "Total_Cost_F1_Thr_EUR": fm_f1["total_cost_eur"],
            "Net_Savings_F1_Thr_EUR": fm_f1["net_savings_eur"],
            "Savings_Pct_F1_Thr": fm_f1["savings_pct"],
            "Cost_Opt_Thr": thr_cost,
            "Total_Cost_Opt_Thr_EUR": fm_cost["total_cost_eur"],
            "FN_Loss_Opt_Thr_EUR": fm_cost["fn_loss_eur"],
            "FP_Cost_Opt_Thr_EUR": fm_cost["fp_cost_total_eur"],
            "Net_Savings_Opt_Thr_EUR": fm_cost["net_savings_eur"],
            "Savings_Pct_Opt_Thr": fm_cost["savings_pct"],
            "TP_Opt_Thr": fm_cost["tp"],
            "FP_Opt_Thr": fm_cost["fp"],
            "FN_Opt_Thr": fm_cost["fn"],
        })

    for c_fp in fp_cost_grid:
        for m_name in sensitivity_models:
            thr_c, _ = find_cost_optimal_threshold(y_val, val_probs[m_name], val_amounts, fp_cost_eur=c_fp)
            fm_c = compute_financial_metrics(y_test, test_probs[m_name], test_amounts, thr_c, fp_cost_eur=c_fp)
            sensitivity_data[m_name].append(fm_c["total_cost_eur"])

    fin_df = pd.DataFrame(fin_rows)
    fin_df.to_csv(os.path.join(RESULTS_DIR, "financial_cost_summary.csv"), index=False)
    print(fin_df[["Model", "Total_Cost_F1_Thr_EUR", "Savings_Pct_F1_Thr", "Total_Cost_Opt_Thr_EUR", "Savings_Pct_Opt_Thr"]].to_string(index=False))

    plot_financial_cost_analysis(
        fin_df,
        sensitivity_data,
        fp_cost_grid,
        os.path.join(FIGURES_DIR, "fig12_financial_cost_analysis.png"),
    )

    # =========================================================================
    # V2 UPGRADE 5: Chronological (Temporal) Split Evaluation (Concept Drift)
    # =========================================================================
    print("\n[V2 STEP 5] Running Chronological (Temporal) Split Evaluation (Concept Drift)...")
    tdata = load_and_preprocess_temporal_data(csv_path, train_frac=0.70, val_frac=0.15, seed=SEED)
    print(
        f"  Temporal bounds: Train [0h -> {tdata['time_bounds_hours']['train_end_h']:.1f}h] ({tdata['fraud_counts']['train']} frauds), "
        f"Val [{tdata['time_bounds_hours']['train_end_h']:.1f}h -> {tdata['time_bounds_hours']['val_end_h']:.1f}h] ({tdata['fraud_counts']['val']} frauds), "
        f"Test [{tdata['time_bounds_hours']['val_end_h']:.1f}h -> {tdata['time_bounds_hours']['test_end_h']:.1f}h] ({tdata['fraud_counts']['test']} frauds)"
    )

    t_train_loader, t_val_loader, t_test_loader = create_fast_dataloaders(
        tdata["X_train"], tdata["y_train"],
        tdata["X_val"], tdata["y_val"],
        tdata["X_test"], tdata["y_test"],
        batch_size=1024,
        seed=SEED,
    )
    t_prior = float(tdata["n_pos_train"]) / float(tdata["n_pos_train"] + tdata["n_neg_train"])
    t_pos_w = float(np.sqrt(tdata["pos_weight"]))
    best_hidden = [int(x) for x in best_opt["architecture"].split("-")]

    temporal_models_spec = [
        ("Baseline MLP (BCE)", lambda: FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=t_prior), nn.BCEWithLogitsLoss(), 1e-3, 1e-4),
        ("Focal Loss MLP", lambda: FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=t_prior), BinaryFocalLoss(0.75, 2.0), 1e-3, 1e-4),
        ("Optuna Focal MLP", lambda: FraudMLP(30, best_hidden, best_opt["dropout"], best_opt["activation"], True, prior_prob=t_prior), BinaryFocalLoss(best_opt["focal_alpha"], best_opt["focal_gamma"]), best_opt["lr"], best_opt["weight_decay"]),
        ("Tabular ResNet (Focal)", lambda: TabularResNet(30, 128, 3, 0.25, "silu", prior_prob=t_prior), BinaryFocalLoss(best_opt["focal_alpha"], best_opt["focal_gamma"]), 1e-3, 2.5e-4),
    ]

    temporal_metrics = {}
    t_val_probs = {}
    t_test_probs = {}

    for m_name, m_fn, crit, lr_v, wd_v in temporal_models_spec:
        set_seed(SEED)
        mdl = m_fn()
        mdl, hist = train_mlp_model(mdl, t_train_loader, t_val_loader, crit, lr=lr_v, weight_decay=wd_v, epochs=28, patience=7, device=device, verbose=False)
        _, _, vp = predict_dataloader(mdl, t_val_loader, crit.to(device), device)
        _, _, tp = predict_dataloader(mdl, t_test_loader, crit.to(device), device)
        thr_t, _ = find_optimal_threshold(tdata["y_val"], vp)
        temporal_metrics[m_name] = compute_metrics(tdata["y_test"], tp, threshold=thr_t)
        temporal_metrics[m_name]["val_pr_auc"] = compute_metrics(tdata["y_val"], vp, threshold=thr_t)["pr_auc"]
        t_val_probs[m_name] = vp
        t_test_probs[m_name] = tp

    # XGBoost on temporal split
    xgb_t = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=t_pos_w, eval_metric="aucpr", early_stopping_rounds=30,
        random_state=SEED, n_jobs=-1, tree_method="hist",
    )
    xgb_t.fit(tdata["X_train"], tdata["y_train"], eval_set=[(tdata["X_val"], tdata["y_val"])], verbose=False)
    vp_xgb_t = xgb_t.predict_proba(tdata["X_val"])[:, 1]
    tp_xgb_t = xgb_t.predict_proba(tdata["X_test"])[:, 1]
    thr_xgb_t, _ = find_optimal_threshold(tdata["y_val"], vp_xgb_t)
    temporal_metrics["XGBoost (Baseline)"] = compute_metrics(tdata["y_test"], tp_xgb_t, threshold=thr_xgb_t)
    temporal_metrics["XGBoost (Baseline)"]["val_pr_auc"] = compute_metrics(tdata["y_val"], vp_xgb_t, threshold=thr_xgb_t)["pr_auc"]

    # Hybrid Ensemble on temporal split (using calibrated probabilities)
    cal_t_mlp = evaluate_calibration(tdata["y_val"], t_val_probs["Optuna Focal MLP"], tdata["y_test"], t_test_probs["Optuna Focal MLP"])
    cal_t_xgb = evaluate_calibration(tdata["y_val"], vp_xgb_t, tdata["y_test"], tp_xgb_t)
    w_t, _ = fit_ensemble_weight(tdata["y_val"], cal_t_mlp["val_probs_cal"], cal_t_xgb["val_probs_cal"])
    vp_ens_t = w_t * cal_t_mlp["val_probs_cal"] + (1.0 - w_t) * cal_t_xgb["val_probs_cal"]
    tp_ens_t = w_t * cal_t_mlp["test_probs_cal"] + (1.0 - w_t) * cal_t_xgb["test_probs_cal"]
    thr_ens_t, _ = find_optimal_threshold(tdata["y_val"], vp_ens_t)
    temporal_metrics[m_name_ens] = compute_metrics(tdata["y_test"], tp_ens_t, threshold=thr_ens_t)
    temporal_metrics[m_name_ens]["val_pr_auc"] = compute_metrics(tdata["y_val"], vp_ens_t, threshold=thr_ens_t)["pr_auc"]

    temp_rows = []
    for m_name, tm in temporal_metrics.items():
        rm = ordered_test_metrics[m_name]
        temp_rows.append({
            "Model": m_name,
            "Random_Test_PR_AUC": rm["pr_auc"],
            "Temporal_Test_PR_AUC": tm["pr_auc"],
            "Delta_PR_AUC": tm["pr_auc"] - rm["pr_auc"],
            "Random_Test_F1": rm["f1"],
            "Temporal_Test_F1": tm["f1"],
            "Delta_F1": tm["f1"] - rm["f1"],
            "Temporal_Precision": tm["precision"],
            "Temporal_Recall": tm["recall"],
            "Temporal_TP": tm["tp"],
            "Temporal_FP": tm["fp"],
            "Temporal_FN": tm["fn"],
        })
    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(os.path.join(RESULTS_DIR, "temporal_split_summary.csv"), index=False)
    print(temp_df[["Model", "Random_Test_PR_AUC", "Temporal_Test_PR_AUC", "Random_Test_F1", "Temporal_Test_F1", "Temporal_TP", "Temporal_FP"]].to_string(index=False))

    plot_temporal_vs_random(ordered_test_metrics, temporal_metrics, os.path.join(FIGURES_DIR, "fig10_temporal_vs_random.png"))

    # =========================================================================
    # V2 UPGRADE 6: 5-Fold Stratified Cross-Validation (Mean +/- Std)
    # =========================================================================
    print("\n[V2 STEP 6] Running 5-Fold Stratified Cross-Validation across 6 models...")
    feature_cols = data["feature_cols"]
    X_all_df = df_raw[feature_cols].copy()
    y_all = df_raw["Class"].values.astype(np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_model_names = [
        "Baseline MLP (BCE)",
        "Focal Loss MLP",
        "Optuna Focal MLP",
        "Tabular ResNet (Focal)",
        "XGBoost (Baseline)",
        m_name_ens,
    ]
    cv_records = {m: {"pr_auc": [], "roc_auc": [], "f1": [], "precision": [], "recall": [], "mcc": []} for m in cv_model_names}

    for fold_idx, (tr_val_idx, te_idx) in enumerate(skf.split(X_all_df, y_all), start=1):
        # Inner validation split (15% of outer training folds) for early stopping & threshold calibration
        X_tr_val = X_all_df.iloc[tr_val_idx]
        y_tr_val = y_all[tr_val_idx]
        X_te_raw = X_all_df.iloc[te_idx]
        y_te = y_all[te_idx]

        X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
            X_tr_val, y_tr_val, test_size=0.15, stratify=y_tr_val, random_state=SEED + fold_idx
        )

        # Leak-free RobustScaler fitted strictly on fold training split
        sc_fold = RobustScaler()
        X_tr_s, X_va_s, X_te_s = X_tr_raw.copy(), X_va_raw.copy(), X_te_raw.copy()
        X_tr_s[["Time", "Amount"]] = sc_fold.fit_transform(X_tr_raw[["Time", "Amount"]])
        X_va_s[["Time", "Amount"]] = sc_fold.transform(X_va_raw[["Time", "Amount"]])
        X_te_s[["Time", "Amount"]] = sc_fold.transform(X_te_raw[["Time", "Amount"]])

        X_tr_np = X_tr_s.values.astype(np.float32)
        X_va_np = X_va_s.values.astype(np.float32)
        X_te_np = X_te_s.values.astype(np.float32)

        f_prior = float((y_tr == 1).sum()) / float(len(y_tr))
        f_pos_w = float(np.sqrt((y_tr == 0).sum() / max(1, (y_tr == 1).sum())))

        tr_ld, va_ld, te_ld = create_fast_dataloaders(
            X_tr_np, y_tr, X_va_np, y_va, X_te_np, y_te, batch_size=1024, seed=SEED + fold_idx
        )

        fold_vp = {}
        fold_tp = {}

        for m_name, m_fn, crit, lr_v, wd_v in [
            ("Baseline MLP (BCE)", lambda: FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=f_prior), nn.BCEWithLogitsLoss(), 1e-3, 1e-4),
            ("Focal Loss MLP", lambda: FraudMLP(30, [128, 64, 32], 0.30, "relu", True, prior_prob=f_prior), BinaryFocalLoss(0.75, 2.0), 1e-3, 1e-4),
            ("Optuna Focal MLP", lambda: FraudMLP(30, best_hidden, best_opt["dropout"], best_opt["activation"], True, prior_prob=f_prior), BinaryFocalLoss(best_opt["focal_alpha"], best_opt["focal_gamma"]), best_opt["lr"], best_opt["weight_decay"]),
            ("Tabular ResNet (Focal)", lambda: TabularResNet(30, 128, 3, 0.25, "silu", prior_prob=f_prior), BinaryFocalLoss(best_opt["focal_alpha"], best_opt["focal_gamma"]), 1e-3, 2.5e-4),
        ]:
            set_seed(SEED + fold_idx)
            mdl = m_fn()
            mdl, _ = train_mlp_model(mdl, tr_ld, va_ld, crit, lr=lr_v, weight_decay=wd_v, epochs=25, patience=6, device=device, verbose=False)
            _, _, vp = predict_dataloader(mdl, va_ld, crit.to(device), device)
            _, _, tp = predict_dataloader(mdl, te_ld, crit.to(device), device)
            fold_vp[m_name] = vp
            fold_tp[m_name] = tp

        # XGBoost fold
        xgb_f = xgb.XGBClassifier(
            n_estimators=450, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=f_pos_w, eval_metric="aucpr", early_stopping_rounds=25,
            random_state=SEED + fold_idx, n_jobs=-1, tree_method="hist",
        )
        xgb_f.fit(X_tr_np, y_tr, eval_set=[(X_va_np, y_va)], verbose=False)
        fold_vp["XGBoost (Baseline)"] = xgb_f.predict_proba(X_va_np)[:, 1]
        fold_tp["XGBoost (Baseline)"] = xgb_f.predict_proba(X_te_np)[:, 1]

        # Hybrid Ensemble fold
        c_mlp = evaluate_calibration(y_va, fold_vp["Optuna Focal MLP"], y_te, fold_tp["Optuna Focal MLP"])
        c_xgb = evaluate_calibration(y_va, fold_vp["XGBoost (Baseline)"], y_te, fold_tp["XGBoost (Baseline)"])
        w_f, _ = fit_ensemble_weight(y_va, c_mlp["val_probs_cal"], c_xgb["val_probs_cal"])
        fold_vp[m_name_ens] = w_f * c_mlp["val_probs_cal"] + (1.0 - w_f) * c_xgb["val_probs_cal"]
        fold_tp[m_name_ens] = w_f * c_mlp["test_probs_cal"] + (1.0 - w_f) * c_xgb["test_probs_cal"]

        fold_log = []
        for m_name in cv_model_names:
            thr_f, _ = find_optimal_threshold(y_va, fold_vp[m_name])
            mt = compute_metrics(y_te, fold_tp[m_name], threshold=thr_f)
            for k in ["pr_auc", "roc_auc", "f1", "precision", "recall", "mcc"]:
                cv_records[m_name][k].append(mt[k])
            fold_log.append(f"{m_name.split(' ')[0]}:{mt['pr_auc']:.3f}/{mt['f1']:.3f}")
        print(f"  [Fold {fold_idx}/5] " + " | ".join(fold_log))

    cv_rows = []
    for m_name in cv_model_names:
        rec = cv_records[m_name]
        cv_rows.append({
            "Model": m_name,
            "CV_PR_AUC_Mean": float(np.mean(rec["pr_auc"])),
            "CV_PR_AUC_Std": float(np.std(rec["pr_auc"], ddof=1)),
            "CV_ROC_AUC_Mean": float(np.mean(rec["roc_auc"])),
            "CV_ROC_AUC_Std": float(np.std(rec["roc_auc"], ddof=1)),
            "CV_F1_Mean": float(np.mean(rec["f1"])),
            "CV_F1_Std": float(np.std(rec["f1"], ddof=1)),
            "CV_Precision_Mean": float(np.mean(rec["precision"])),
            "CV_Precision_Std": float(np.std(rec["precision"], ddof=1)),
            "CV_Recall_Mean": float(np.mean(rec["recall"])),
            "CV_Recall_Std": float(np.std(rec["recall"], ddof=1)),
            "CV_MCC_Mean": float(np.mean(rec["mcc"])),
            "CV_MCC_Std": float(np.std(rec["mcc"], ddof=1)),
        })
    cv_summary_df = pd.DataFrame(cv_rows)
    cv_summary_df.to_csv(os.path.join(RESULTS_DIR, "kfold_cv_summary.csv"), index=False)
    print("\n=== 5-FOLD STRATIFIED CV SUMMARY ===")
    print(cv_summary_df[["Model", "CV_PR_AUC_Mean", "CV_PR_AUC_Std", "CV_F1_Mean", "CV_F1_Std", "CV_Precision_Mean", "CV_Recall_Mean"]].to_string(index=False))

    cv_sig = {
        "Ensemble_vs_Optuna_PR_AUC": paired_cv_significance(cv_records[m_name_ens]["pr_auc"], cv_records["Optuna Focal MLP"]["pr_auc"]),
        "Ensemble_vs_XGBoost_PR_AUC": paired_cv_significance(cv_records[m_name_ens]["pr_auc"], cv_records["XGBoost (Baseline)"]["pr_auc"]),
        "Optuna_vs_XGBoost_PR_AUC": paired_cv_significance(cv_records["Optuna Focal MLP"]["pr_auc"], cv_records["XGBoost (Baseline)"]["pr_auc"]),
        "Ensemble_vs_Baseline_F1": paired_cv_significance(cv_records[m_name_ens]["f1"], cv_records["Baseline MLP (BCE)"]["f1"]),
        "Optuna_vs_Baseline_F1": paired_cv_significance(cv_records["Optuna Focal MLP"]["f1"], cv_records["Baseline MLP (BCE)"]["f1"]),
    }

    plot_kfold_cv_results(cv_summary_df, os.path.join(FIGURES_DIR, "fig11_kfold_cv.png"))

    # =========================================================================
    # V2 UPGRADE 7: Cross-Model SHAP Comparison (MLP vs XGBoost) + Disagreement Analysis
    # =========================================================================
    print("\n[V2 STEP 7] Running Cross-Model SHAP Comparison (XGBoost TreeExplainer vs. MLP)...")
    bundle = joblib.load(os.path.join(MODELS_DIR, "dashboard_bundle.joblib"))
    X_explain_df = bundle["X_explain_df"]
    X_explain_raw_df = bundle["X_explain_raw_df"]
    y_explain = bundle["y_explain"]
    mlp_shap_vals = bundle["shap_values"]

    tree_explainer = shap.TreeExplainer(xgb_model)
    xgb_shap_raw = tree_explainer.shap_values(X_explain_df.values.astype(np.float32))
    if isinstance(xgb_shap_raw, list):
        xgb_shap_vals = np.array(xgb_shap_raw[-1])
    else:
        xgb_shap_vals = np.array(xgb_shap_raw)
    if xgb_shap_vals.ndim == 3:
        xgb_shap_vals = xgb_shap_vals[:, :, -1]

    mlp_mean_abs = np.abs(mlp_shap_vals).mean(axis=0)
    xgb_mean_abs = np.abs(xgb_shap_vals).mean(axis=0)
    mlp_norm = 100.0 * mlp_mean_abs / mlp_mean_abs.sum()
    xgb_norm = 100.0 * xgb_mean_abs / xgb_mean_abs.sum()
    rho, rho_pval = spearmanr(mlp_mean_abs, xgb_mean_abs)

    shap_cmp_df = pd.DataFrame({
        "Feature": feature_cols,
        "MLP_Mean_Abs_SHAP": mlp_mean_abs,
        "XGB_Mean_Abs_SHAP": xgb_mean_abs,
        "MLP_Norm_SHAP": mlp_norm,
        "XGB_Norm_SHAP": xgb_norm,
        "Avg_Norm_SHAP": 0.5 * (mlp_norm + xgb_norm),
    }).sort_values("Avg_Norm_SHAP", ascending=False).reset_index(drop=True)
    shap_cmp_df.to_csv(os.path.join(RESULTS_DIR, "shap_mlp_vs_xgb.csv"), index=False)

    # Disagreement breakdown on the 74 held-out test frauds
    fraud_mask = (y_test == 1)
    mlp_caught = (test_probs["Optuna Focal MLP"][fraud_mask] >= ordered_test_metrics["Optuna Focal MLP"]["threshold"])
    xgb_caught = (test_probs["XGBoost (Baseline)"][fraud_mask] >= ordered_test_metrics["XGBoost (Baseline)"]["threshold"])
    ens_caught = (test_probs[m_name_ens][fraud_mask] >= ordered_test_metrics[m_name_ens]["threshold"])
    res_caught = (test_probs[m_name_res][fraud_mask] >= ordered_test_metrics[m_name_res]["threshold"])

    disagreement_counts = {
        "both_caught": int(np.sum(mlp_caught & xgb_caught)),
        "mlp_only": int(np.sum(mlp_caught & (~xgb_caught))),
        "xgb_only": int(np.sum((~mlp_caught) & xgb_caught)),
        "both_missed": int(np.sum((~mlp_caught) & (~xgb_caught))),
        "ensemble_caught": int(np.sum(ens_caught)),
        "resnet_caught": int(np.sum(res_caught)),
    }
    print(f"  Spearman rank correlation (MLP vs XGB SHAP): rho = {rho:.4f} (p = {rho_pval:.2e})")
    print(f"  Test Fraud Breakdown (74 total): {disagreement_counts}")

    # Save specific disagreement cases (frauds caught by only one of MLP or XGBoost)
    fraud_test_indices = np.where(fraud_mask)[0]
    dis_rows = []
    for loc_i, orig_i in enumerate(fraud_test_indices):
        if mlp_caught[loc_i] != xgb_caught[loc_i]:
            dis_rows.append({
                "Test_Index": int(orig_i),
                "Amount_EUR": float(test_amounts[orig_i]),
                "Time_Hours": float(data["X_test_raw_df"].iloc[orig_i]["Time"] / 3600.0),
                "V14": float(data["X_test_raw_df"].iloc[orig_i]["V14"]),
                "V4": float(data["X_test_raw_df"].iloc[orig_i]["V4"]),
                "V10": float(data["X_test_raw_df"].iloc[orig_i]["V10"]),
                "MLP_Prob": float(test_probs["Optuna Focal MLP"][orig_i]),
                "XGB_Prob": float(test_probs["XGBoost (Baseline)"][orig_i]),
                "Ens_Prob": float(test_probs[m_name_ens][orig_i]),
                "Caught_By": "MLP_Only" if mlp_caught[loc_i] else "XGB_Only",
                "Ensemble_Caught": bool(ens_caught[loc_i]),
            })
    dis_df = pd.DataFrame(dis_rows)
    dis_df.to_csv(os.path.join(RESULTS_DIR, "disagreement_cases.csv"), index=False)

    plot_shap_mlp_vs_xgb(
        shap_cmp_df,
        float(rho),
        disagreement_counts,
        os.path.join(FIGURES_DIR, "fig14_shap_mlp_vs_xgb.png"),
    )

    # Update dashboard bundle with V2 artifacts (ResNet probs, Ensemble probs, XGB SHAP, test_amounts)
    # Match explain_idx used in V1 bundle
    rng = np.random.default_rng(SEED)
    test_fraud_idx = np.where(y_test == 1)[0]
    test_legit_idx = rng.choice(np.where(y_test == 0)[0], size=226, replace=False)
    explain_idx = np.concatenate([test_fraud_idx, test_legit_idx])

    bundle["probs_resnet"] = test_probs[m_name_res][explain_idx]
    bundle["probs_ensemble"] = test_probs[m_name_ens][explain_idx]
    bundle["xgb_shap_values"] = xgb_shap_vals
    bundle["summary_df"] = summary_df
    bundle["ensemble_weight_mlp"] = ens_w
    bundle["ensemble_threshold"] = thr_ens
    bundle["resnet_threshold"] = thr_res
    bundle["full_test_probs"] = {k: v.astype(np.float32) for k, v in ordered_test_probs.items()}
    bundle["full_y_test"] = y_test.astype(np.int8)
    bundle["full_test_amounts"] = test_amounts.astype(np.float32)
    joblib.dump(bundle, os.path.join(MODELS_DIR, "dashboard_bundle.joblib"))

    # Save consolidated V2 JSON summary
    v2_summary = {
        "ensemble": {
            "weight_mlp": ens_w,
            "weight_xgb": 1.0 - ens_w,
            "val_pr_auc": ens_val_pr,
            "threshold": thr_ens,
            "test_metrics": ordered_test_metrics[m_name_ens],
        },
        "tabular_resnet": {
            "config": {"hidden_dim": 128, "num_blocks": 3, "dropout": 0.25, "activation": "silu"},
            "threshold": thr_res,
            "test_metrics": ordered_test_metrics[m_name_res],
        },
        "temporal_split": {
            "time_bounds_hours": tdata["time_bounds_hours"],
            "fraud_counts": tdata["fraud_counts"],
            "metrics": temporal_metrics,
        },
        "kfold_cv": {
            "n_splits": 5,
            "per_fold_records": cv_records,
            "significance_tests": cv_sig,
        },
        "mcnemar_tests": mcnemar_results,
        "shap_alignment": {
            "spearman_rho": float(rho),
            "spearman_pvalue": float(rho_pval),
            "disagreement_counts": disagreement_counts,
        },
    }
    with open(os.path.join(RESULTS_DIR, "v2_summary.json"), "w") as f:
        json.dump(v2_summary, f, indent=2)

    print(f"\n[V2 SUCCESS] All V2 upgrades completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

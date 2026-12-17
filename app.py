import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import matplotlib.pyplot as plt
import streamlit as st

from src.models import FraudMLP
from src.v2_analysis import compute_financial_metrics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard (V2)",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.45rem; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(os.path.join(MODELS_DIR, "dashboard_bundle.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "robust_scaler.joblib"))

    ckpt = torch.load(os.path.join(MODELS_DIR, "optuna_focal_mlp.pt"), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mlp_model = FraudMLP(
        input_dim=cfg["input_dim"],
        hidden_dims=cfg["hidden_dims"],
        dropout=cfg["dropout"],
        activation=cfg["activation"],
        use_batchnorm=cfg["use_batchnorm"],
    )
    mlp_model.load_state_dict(ckpt["state_dict"])
    mlp_model.eval()

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(os.path.join(MODELS_DIR, "xgboost_model.json"))

    with open(os.path.join(RESULTS_DIR, "all_metrics.json"), "r") as f:
        all_metrics = json.load(f)
    with open(os.path.join(RESULTS_DIR, "optuna_summary.json"), "r") as f:
        optuna_summary = json.load(f)

    v2_summary = None
    v2_path = os.path.join(RESULTS_DIR, "v2_summary.json")
    if os.path.exists(v2_path):
        with open(v2_path, "r") as f:
            v2_summary = json.load(f)

    trials_df = pd.read_csv(os.path.join(RESULTS_DIR, "optuna_trials.csv"))
    shap_imp_df = pd.read_csv(os.path.join(RESULTS_DIR, "shap_feature_importance.csv"))

    optional_dfs = {}
    for key, fname in [
        ("temporal", "temporal_split_summary.csv"),
        ("kfold", "kfold_cv_summary.csv"),
        ("financial", "financial_cost_summary.csv"),
        ("calibration", "calibration_summary.csv"),
        ("shap_cmp", "shap_mlp_vs_xgb.csv"),
        ("disagreements", "disagreement_cases.csv"),
    ]:
        fpath = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(fpath):
            optional_dfs[key] = pd.read_csv(fpath)

    return {
        "bundle": bundle,
        "scaler": scaler,
        "mlp_model": mlp_model,
        "mlp_config": cfg,
        "xgb_model": xgb_model,
        "all_metrics": all_metrics,
        "optuna_summary": optuna_summary,
        "v2_summary": v2_summary,
        "trials_df": trials_df,
        "shap_imp_df": shap_imp_df,
        "v2_dfs": optional_dfs,
    }


def main():
    st.title("Credit Card Fraud Detection - V2 Evaluation, Cost & SHAP Explorer")
    st.caption(
        "Research Project #1 (V2 Revision) | Course: AAIMR (Prof. Dr. Costin Badica) | Student: George-Catalin Rece"
    )

    if not os.path.exists(os.path.join(MODELS_DIR, "dashboard_bundle.joblib")):
        st.warning("Model files not found. Run `python run_experiments.py` and `python run_v2_experiments.py` first.")
        return

    art = load_artifacts()
    bundle = art["bundle"]
    summary_df = bundle["summary_df"]
    test_metrics = art["all_metrics"]["test"]
    v2_dfs = art["v2_dfs"]

    best_mlp = test_metrics["Optuna Focal MLP"]
    xgb_m = test_metrics["XGBoost (Baseline)"]
    ens_m = test_metrics.get("Hybrid Ensemble (MLP+XGB)")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Dataset Size", "284,807", "492 Frauds (0.1727%)")
    col2.metric("Optuna MLP Test F1", f"{best_mlp['f1']:.4f}", f"PR-AUC: {best_mlp['pr_auc']:.4f} | 58/74 TP")
    if ens_m:
        col3.metric("Hybrid Ensemble PR-AUC", f"{ens_m['pr_auc']:.4f}", f"Precision: {ens_m['precision']*100:.1f}% (2 FP)")
    else:
        col3.metric("Optuna MLP ROC-AUC", f"{best_mlp['roc_auc']:.4f}", f"MCC: {best_mlp['mcc']:.4f}")
    col4.metric("XGBoost Test PR-AUC", f"{xgb_m['pr_auc']:.4f}", f"F1: {xgb_m['f1']:.4f} | 54/74 TP")
    if "kfold" in v2_dfs:
        ens_cv = v2_dfs["kfold"].loc[v2_dfs["kfold"]["Model"] == "Hybrid Ensemble (MLP+XGB)"].iloc[0]
        col5.metric("5-Fold CV Best F1 (Ens)", f"{ens_cv['CV_F1_Mean']:.4f}", f"+/- {ens_cv['CV_F1_Std']:.4f}")
    else:
        col5.metric("Test Frauds Caught (MLP)", f"{best_mlp['tp']} / 74", f"{best_mlp['fp']} False Positives")

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Model Comparison & Validation",
        "2. Transaction Inspector & Cross-SHAP",
        "3. Financial Cost Simulator (EUR) & Calibration",
        "4. Optuna Tuning",
        "5. Dataset & Training Plots",
    ])

    with tab1:
        st.subheader("Held-Out Random Stratified Test Set (N = 42,722 | 74 Frauds)")
        display_cols = [
            "Model",
            "Val_PR_AUC",
            "Test_PR_AUC",
            "Test_ROC_AUC",
            "Test_F1",
            "Test_Precision",
            "Test_Recall",
            "Test_MCC",
            "Opt_Threshold",
            "TP",
            "FP",
            "FN",
        ]
        st.dataframe(
            summary_df[display_cols].style.format({
                "Val_PR_AUC": "{:.4f}",
                "Test_PR_AUC": "{:.4f}",
                "Test_ROC_AUC": "{:.4f}",
                "Test_F1": "{:.4f}",
                "Test_Precision": "{:.4f}",
                "Test_Recall": "{:.4f}",
                "Test_MCC": "{:.4f}",
                "Opt_Threshold": "{:.3f}",
            }),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.image(
                os.path.join(FIGURES_DIR, "fig4_pr_and_roc_curves.png"),
                caption="Precision-Recall and ROC curves across all 7 models.",
                use_container_width=True,
            )
        with c2:
            st.image(
                os.path.join(FIGURES_DIR, "fig6_model_comparison_bars.png"),
                caption="Multi-metric comparison on the held-out test set.",
                use_container_width=True,
            )

        st.image(
            os.path.join(FIGURES_DIR, "fig5_confusion_matrices.png"),
            caption="Confusion matrices at validation-calibrated thresholds.",
            use_container_width=True,
        )

        if "kfold" in v2_dfs and "temporal" in v2_dfs:
            st.divider()
            st.subheader("V2 Robustness Validation: 5-Fold Stratified CV & Chronological Split")
            v1_col, v2_col = st.columns(2)
            with v1_col:
                st.markdown("#### 5-Fold Stratified Cross-Validation (Mean +/- Std)")
                st.image(os.path.join(FIGURES_DIR, "fig11_kfold_cv.png"), use_container_width=True)
                st.dataframe(
                    v2_dfs["kfold"].style.format({c: "{:.4f}" for c in v2_dfs["kfold"].columns if c != "Model"}),
                    use_container_width=True,
                )
            with v2_col:
                st.markdown("#### Chronological (Temporal) Split vs. Random Split")
                st.image(os.path.join(FIGURES_DIR, "fig10_temporal_vs_random.png"), use_container_width=True)
                st.dataframe(
                    v2_dfs["temporal"][
                        ["Model", "Random_Test_PR_AUC", "Temporal_Test_PR_AUC", "Random_Test_F1", "Temporal_Test_F1", "Temporal_TP", "Temporal_FP"]
                    ].style.format({
                        "Random_Test_PR_AUC": "{:.4f}",
                        "Temporal_Test_PR_AUC": "{:.4f}",
                        "Random_Test_F1": "{:.4f}",
                        "Temporal_Test_F1": "{:.4f}",
                    }),
                    use_container_width=True,
                )

    with tab2:
        st.subheader("Single Transaction Inspector & Cross-Model SHAP (MLP vs. XGBoost)")
        X_exp = bundle["X_explain_df"]
        X_raw = bundle["X_explain_raw_df"]
        y_exp = bundle["y_explain"]
        p_mlp = bundle["probs_mlp"]
        p_xgb = bundle["probs_xgb"]
        p_res = bundle.get("probs_resnet", None)
        p_ens = bundle.get("probs_ensemble", None)
        shap_mlp = bundle["shap_values"]
        shap_xgb = bundle.get("xgb_shap_values", None)
        feat_cols = bundle["feature_cols"]

        filter_type = st.radio(
            "Filter test subset:",
            ["All Sampled (300)", "Fraud Only (74)", "MLP vs XGB Disagreements (Frauds)", "Legitimate Only (226)"],
            horizontal=True,
        )
        mlp_thr_ref = float(art["mlp_config"]["threshold"])
        xgb_thr_ref = float(test_metrics["XGBoost (Baseline)"]["threshold"])
        if "Fraud Only" in filter_type:
            valid_indices = np.where(y_exp == 1)[0]
        elif "Disagreements" in filter_type:
            valid_indices = np.where(
                (y_exp == 1) & ((p_mlp >= mlp_thr_ref) != (p_xgb >= xgb_thr_ref))
            )[0]
        elif "Legitimate Only" in filter_type:
            valid_indices = np.where(y_exp == 0)[0]
        else:
            valid_indices = np.arange(len(y_exp))

        options = [
            f"Sample #{i:03d} | True: {'FRAUD' if y_exp[i]==1 else 'LEGIT'} | "
            f"Amount: {X_raw.iloc[i]['Amount']:.2f} EUR | MLP: {p_mlp[i]:.4f} | XGB: {p_xgb[i]:.4f}"
            + (f" | Ens: {p_ens[i]:.4f}" if p_ens is not None else "")
            for i in valid_indices
        ]
        selected_str = st.selectbox("Select transaction:", options)
        sel_idx = int(selected_str.split("#")[1].split(" ")[0])

        threshold_slider = st.slider(
            "Decision Threshold (MLP / Ensemble):",
            min_value=0.05,
            max_value=0.95,
            value=float(art["mlp_config"]["threshold"]),
            step=0.01,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        gt_label = "FRAUD (1)" if y_exp[sel_idx] == 1 else "LEGITIMATE (0)"
        k1.metric("True Label", gt_label)
        k2.metric("Optuna MLP", f"{p_mlp[sel_idx]:.4f}", "FRAUD" if p_mlp[sel_idx] >= threshold_slider else "LEGIT")
        k3.metric("XGBoost", f"{p_xgb[sel_idx]:.4f}", "FRAUD" if p_xgb[sel_idx] >= test_metrics["XGBoost (Baseline)"]["threshold"] else "LEGIT")
        if p_ens is not None:
            k4.metric("Hybrid Ensemble", f"{p_ens[sel_idx]:.4f}", "FRAUD" if p_ens[sel_idx] >= threshold_slider else "LEGIT")
        else:
            k4.metric("Tabular ResNet", f"{p_res[sel_idx]:.4f}" if p_res is not None else "N/A")
        k5.metric("Amount", f"{X_raw.iloc[sel_idx]['Amount']:.2f} EUR", f"Time: {X_raw.iloc[sel_idx]['Time']/3600:.1f}h")

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("#### Local SHAP - Optuna Focal MLP (`GradientExplainer`)")
            sv = shap_mlp[sel_idx]
            fv = X_exp.iloc[sel_idx].values
            top_k = np.argsort(np.abs(sv))[::-1][:10][::-1]
            fig, ax = plt.subplots(figsize=(7.5, 4.4))
            labels = [f"{feat_cols[i]} = {fv[i]:.2f}" for i in top_k]
            vals = sv[top_k]
            ax.barh(labels, vals, color=["#DC2626" if v > 0 else "#2563EB" for v in vals], edgecolor="black", height=0.6)
            ax.axvline(0.0, color="black", linewidth=1.0)
            ax.set_xlabel("SHAP Value (+ Fraud, - Legit)")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with right_col:
            if shap_xgb is not None:
                st.markdown("#### Local SHAP - XGBoost (`TreeExplainer`)")
                sv_x = shap_xgb[sel_idx]
                fv = X_exp.iloc[sel_idx].values
                top_kx = np.argsort(np.abs(sv_x))[::-1][:10][::-1]
                fig, ax = plt.subplots(figsize=(7.5, 4.4))
                labels_x = [f"{feat_cols[i]} = {fv[i]:.2f}" for i in top_kx]
                vals_x = sv_x[top_kx]
                ax.barh(labels_x, vals_x, color=["#DC2626" if v > 0 else "#2563EB" for v in vals_x], edgecolor="black", height=0.6)
                ax.axvline(0.0, color="black", linewidth=1.0)
                ax.set_xlabel("SHAP Value (+ Fraud, - Legit)")
                ax.grid(axis="x", linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.image(os.path.join(FIGURES_DIR, "fig8_shap_global.png"), use_container_width=True)

        st.divider()
        sc1, sc2 = st.columns(2)
        with sc1:
            st.image(os.path.join(FIGURES_DIR, "fig8_shap_global.png"), caption="Global SHAP Importance (Optuna MLP)", use_container_width=True)
        with sc2:
            if os.path.exists(os.path.join(FIGURES_DIR, "fig14_shap_mlp_vs_xgb.png")):
                st.image(os.path.join(FIGURES_DIR, "fig14_shap_mlp_vs_xgb.png"), caption="Cross-Model SHAP Alignment & Error Complementarity", use_container_width=True)

    with tab3:
        st.subheader("Interactive Financial Cost Simulator (EUR) & Probability Calibration")
        if "full_test_probs" in bundle:
            sim_col1, sim_col2, sim_col3 = st.columns(3)
            with sim_col1:
                sim_model = st.selectbox("Model to simulate:", list(bundle["full_test_probs"].keys()), index=3)
            with sim_col2:
                fp_cost_eur = st.slider("False Positive Investigation Cost (EUR):", min_value=1.0, max_value=50.0, value=10.0, step=1.0)
            with sim_col3:
                default_thr = float(test_metrics[sim_model]["threshold"])
                sim_thr = st.slider("Operating Decision Threshold:", min_value=0.01, max_value=0.99, value=min(max(default_thr, 0.01), 0.99), step=0.01)

            fm = compute_financial_metrics(
                bundle["full_y_test"],
                bundle["full_test_probs"][sim_model],
                bundle["full_test_amounts"],
                threshold=sim_thr,
                fp_cost_eur=fp_cost_eur,
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("No-Model Exposure", f"€{fm['no_model_loss_eur']:,.2f}", "74 Test Frauds")
            m2.metric("Missed Fraud (FN)", f"€{fm['fn_loss_eur']:,.2f}", f"{fm['fn']} Missed Frauds")
            m3.metric("Alert Cost (FP)", f"€{fm['fp_cost_total_eur']:,.2f}", f"{fm['fp']} False Positives")
            m4.metric("Total Cost", f"€{fm['total_cost_eur']:,.2f}")
            m5.metric("Net Savings", f"€{fm['net_savings_eur']:,.2f}", f"{fm['savings_pct']:.2f}% Saved")

        st.divider()
        fc1, fc2 = st.columns(2)
        with fc1:
            if os.path.exists(os.path.join(FIGURES_DIR, "fig12_financial_cost_analysis.png")):
                st.image(os.path.join(FIGURES_DIR, "fig12_financial_cost_analysis.png"), caption="Financial Loss & FP Cost Sensitivity (EUR)", use_container_width=True)
        with fc2:
            if os.path.exists(os.path.join(FIGURES_DIR, "fig13_calibration_analysis.png")):
                st.image(os.path.join(FIGURES_DIR, "fig13_calibration_analysis.png"), caption="Reliability Diagrams & Logit Calibration (ECE)", use_container_width=True)

        if "calibration" in v2_dfs:
            st.markdown("#### Calibration Metrics Before vs. After Logit Calibration (Temperature T, Bias b)")
            st.dataframe(
                v2_dfs["calibration"].style.format({c: "{:.5f}" for c in v2_dfs["calibration"].columns if c != "Model"}),
                use_container_width=True,
            )

    with tab4:
        st.subheader("Optuna Hyperparameter Search Results")
        opt_sum = art["optuna_summary"]
        st.write(f"Best parameters found (Trial #{opt_sum['best_trial_number']}):")
        st.json(opt_sum["best_params"])

        c1, c2 = st.columns(2)
        with c1:
            st.image(os.path.join(FIGURES_DIR, "fig7_optuna_study.png"), caption="Optuna trial history and parameter importance.", use_container_width=True)
        with c2:
            st.image(os.path.join(FIGURES_DIR, "fig2_focal_loss_theory.png"), caption="Focal Loss curves for different gamma values.", use_container_width=True)

        st.markdown("#### All Trials")
        st.dataframe(art["trials_df"], use_container_width=True)

    with tab5:
        st.subheader("Exploratory Data Analysis & Learning Curves")
        st.image(os.path.join(FIGURES_DIR, "fig1_eda_distributions.png"), caption="Dataset distributions.", use_container_width=True)
        st.image(os.path.join(FIGURES_DIR, "fig3_training_curves.png"), caption="Validation PR-AUC and training loss convergence.", use_container_width=True)


if __name__ == "__main__":
    main()

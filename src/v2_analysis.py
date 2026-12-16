"""
V2 Statistical, Calibration, Financial Cost, and Ensemble Analysis Utilities
for Credit Card Fraud Detection.
"""

from typing import Dict, Tuple, Any, List
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import chi2, binomtest, ttest_rel, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Safely converts probabilities in [0, 1] to raw logits."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """
    Computes Expected Calibration Error (ECE) using uniform probability bins.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_calibration_curve_data(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mean_predicted_prob, empirical_positive_rate, bin_counts) for non-empty bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            confs.append(float(y_prob[mask].mean()))
            accs.append(float(y_true[mask].mean()))
            counts.append(cnt)
    return np.array(confs), np.array(accs), np.array(counts)


def fit_temperature_scaling(y_val: np.ndarray, val_probs: np.ndarray) -> Tuple[float, float]:
    """
    Fits post-hoc affine logit calibration (Temperature T and bias shift b):
        p_cal = sigmoid((logit(p) + b) / T)
    minimizing negative log-likelihood on the validation set.
    Using both T and b handles class-weighted models (Weighted MLP, XGBoost)
    whose logits carry a constant log(w+) shift as well as temperature distortion.
    """
    val_logits = probs_to_logits(val_probs)
    y_val_f = np.asarray(y_val, dtype=np.float64)

    def nll_obj(params):
        log_t, bias = params
        t = np.exp(log_t)
        scaled = (val_logits + bias) / t
        p = np.clip(expit(scaled), 1e-12, 1.0 - 1e-12)
        return -np.mean(y_val_f * np.log(p) + (1.0 - y_val_f) * np.log(1.0 - p))

    res = minimize(nll_obj, x0=np.array([0.0, 0.0]), method="BFGS")
    t_opt = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
    b_opt = float(res.x[1])
    return t_opt, b_opt


def apply_temperature_scaling(probs: np.ndarray, temperature: float, bias: float = 0.0) -> np.ndarray:
    """Applies fitted (temperature, bias) calibration to probabilities."""
    raw_logits = probs_to_logits(probs)
    return expit((raw_logits + bias) / max(temperature, 1e-4)).astype(np.float64)


def evaluate_calibration(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Computes pre- and post-calibration ECE, Brier score, and NLL on the test set."""
    ece_before = compute_ece(y_test, test_probs, n_bins=n_bins)
    brier_before = float(brier_score_loss(y_test, test_probs))
    nll_before = float(log_loss(y_test, np.clip(test_probs, 1e-7, 1.0 - 1e-7)))

    t_opt, b_opt = fit_temperature_scaling(y_val, val_probs)
    val_cal = apply_temperature_scaling(val_probs, t_opt, b_opt)
    test_cal = apply_temperature_scaling(test_probs, t_opt, b_opt)

    ece_after = compute_ece(y_test, test_cal, n_bins=n_bins)
    brier_after = float(brier_score_loss(y_test, test_cal))
    nll_after = float(log_loss(y_test, np.clip(test_cal, 1e-7, 1.0 - 1e-7)))

    return {
        "temperature": t_opt,
        "logit_bias": b_opt,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "val_probs_cal": val_cal,
        "test_probs_cal": test_cal,
    }


def fit_ensemble_weight(
    y_val: np.ndarray,
    val_probs_a: np.ndarray,
    val_probs_b: np.ndarray,
    grid_steps: int = 19,
) -> Tuple[float, float]:
    """
    Finds the optimal blending weight w in [0.05, 0.95] maximizing validation PR-AUC:
        p_ens = w * p_a + (1 - w) * p_b
    """
    best_w = 0.5
    best_pr = -1.0
    for w in np.linspace(0.05, 0.95, grid_steps):
        p_blend = w * val_probs_a + (1.0 - w) * val_probs_b
        pr = float(average_precision_score(y_val, p_blend))
        if pr > best_pr:
            best_pr = pr
            best_w = float(w)
    return best_w, best_pr


def compute_financial_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts_eur: np.ndarray,
    threshold: float,
    fp_cost_eur: float = 10.0,
) -> Dict[str, float]:
    """
    Evaluates real-world financial impact in Euros:
      - Missed Fraud (FN): loss equals the transaction's Euro Amount.
      - False Alarm (FP): operational/customer-friction cost equals `fp_cost_eur`.
      - Caught Fraud (TP): saves the transaction's Euro Amount (minus operational check cost if desired,
        here modeled cleanly as avoided fraud loss vs no-model baseline).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)
    amounts = np.asarray(amounts_eur, dtype=np.float64)

    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    tp_mask = (y_true == 1) & (y_pred == 1)

    no_model_loss = float(amounts[y_true == 1].sum())
    fn_loss = float(amounts[fn_mask].sum())
    fp_loss = float(fp_mask.sum() * fp_cost_eur)
    total_cost = fn_loss + fp_loss
    fraud_recovered = float(amounts[tp_mask].sum())
    net_savings = no_model_loss - total_cost
    savings_pct = 100.0 * net_savings / max(no_model_loss, 1e-8)

    return {
        "threshold": float(threshold),
        "fp_cost_eur": float(fp_cost_eur),
        "no_model_loss_eur": no_model_loss,
        "fn_loss_eur": fn_loss,
        "fp_cost_total_eur": fp_loss,
        "total_cost_eur": total_cost,
        "fraud_recovered_eur": fraud_recovered,
        "net_savings_eur": net_savings,
        "savings_pct": savings_pct,
        "tp": int(tp_mask.sum()),
        "fp": int(fp_mask.sum()),
        "fn": int(fn_mask.sum()),
    }


def find_cost_optimal_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_amounts_eur: np.ndarray,
    fp_cost_eur: float = 10.0,
) -> Tuple[float, float]:
    """
    Finds the validation decision threshold tau_cost* minimizing Total Financial Cost (EUR).
    """
    # Candidate thresholds: quantiles + fraud probabilities + dense grid
    cand = np.unique(np.concatenate([
        np.linspace(0.001, 0.999, 400),
        val_probs[y_val == 1],
    ]))
    best_thr = 0.5
    best_cost = float("inf")
    for thr in cand:
        m = compute_financial_metrics(y_val, val_probs, val_amounts_eur, float(thr), fp_cost_eur=fp_cost_eur)
        if m["total_cost_eur"] < best_cost:
            best_cost = m["total_cost_eur"]
            best_thr = float(thr)
    return best_thr, best_cost


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """
    Exact McNemar's test comparing two classifiers' binary predictions on the same test set.
    b = A correct & B wrong; c = A wrong & B correct.
    """
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "p_value": p_val}


def paired_cv_significance(scores_a: List[float], scores_b: List[float]) -> Dict[str, float]:
    """Paired t-test and Wilcoxon signed-rank p-value across K-fold CV scores."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    t_stat, t_pval = ttest_rel(a, b)
    try:
        if np.allclose(diff, 0.0):
            w_pval = 1.0
        else:
            _, w_pval = wilcoxon(diff)
    except Exception:
        w_pval = float("nan")
    return {
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_pval),
        "wilcoxon_pvalue": float(w_pval),
    }

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score, average_precision_score


def recon_errors(model, X):
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X)
        return ((model(X_t) - X_t) ** 2).mean(dim=1).numpy()

def calibrate_threshold(val_err, percentile=95):
    return float(np.percentile(val_err, percentile))

def metrics_from_scores(y_true, scores, threshold):
    yp = (scores > threshold).astype(int)
    return {
        "auc":       float(roc_auc_score(y_true, scores)),
        "f1":        float(f1_score(y_true, yp, zero_division=0)),
        "recall":    float(recall_score(y_true, yp, zero_division=0)),
        "precision": float(precision_score(y_true, yp, zero_division=0)),
    }

def per_type_breakdown(df, label_col="attack", type_col="subcategory", pred_col="pred"):
    return (df[df[label_col] == 1]
            .groupby(type_col)
            .agg(n=(pred_col, "size"),
                 caught=(pred_col, "sum"),
                 mean_err=("error", "mean"))
            .assign(recall=lambda d: d["caught"] / d["n"])
            .sort_values("recall", ascending=False))




# ---------- AIT: window-level evaluation, the same rules for every model ----------

# Attack phases → the attack-step labels they consist of (umbrella labels like 'attacker' / 'escalate' left out).
PHASES = {
    "recon":        ["attacker_vpn", "traceroute", "dns_scan", "network_scan", "service_scan"],
    "web scan":     ["wpscan", "dirb"],
    "webshell":     ["webshell_upload", "webshell_cmd"],
    "cracking":     ["crack_passwords"],
    "escalation":   ["attacker_change_user", "escalated_command", "escalated_sudo_command", "escalated_sudo_session"],
    "exfiltration": ["dnsteal", "exfiltration-service"],
}


def threshold_at_fpr(val_scores: np.ndarray, fpr: float = 0.01) -> float:
    """Score above which only a fraction `fpr` of NORMAL validation windows lie → that's the false-alarm budget."""
    return float(np.quantile(val_scores, 1 - fpr))


def window_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Threshold-free (AUC, AP) and at-threshold (precision, recall, F1, FPR on normal test windows) metrics."""
    pred = (scores > threshold).astype(int)
    return {
        "auc":       float(roc_auc_score(y_true, scores)),
        "ap":        float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall":    float(recall_score(y_true, pred, zero_division=0)),
        "f1":        float(f1_score(y_true, pred, zero_division=0)),
        "fpr":       float(pred[y_true == 0].mean()),
    }


def phase_detection(meta: pd.DataFrame, steps: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """Per attack phase: its windows, how many were flagged, caught at all?, minutes until the first alarm."""
    pred = scores > threshold
    starts = meta["start"].reset_index(drop=True)
    rows = []
    for phase, labels in PHASES.items():
        cols = [c for c in labels if c in steps.columns]
        if not cols:
            continue
        inside = steps[cols].to_numpy().sum(axis=1) > 0          # windows that contain this phase
        if not inside.any():
            continue
        hit = inside & pred
        delay = (starts[hit].min() - starts[inside].min()) / pd.Timedelta("1min") if hit.any() else np.nan
        rows.append({"phase": phase, "windows": int(inside.sum()), "flagged": int(hit.sum()),
                     "caught": bool(hit.any()), "delay_min": delay})
    return pd.DataFrame(rows).set_index("phase")


def false_alarms_per_day(meta: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.Series:
    """Number of NORMAL windows flagged, per day."""
    alarm = (scores > threshold) & (meta["attack"].to_numpy() == 0)
    return pd.Series(alarm, index=meta["start"].dt.date.to_numpy()).groupby(level=0).sum()


def evaluate(name: str, val_scores: np.ndarray, test_scores: np.ndarray,
             meta: pd.DataFrame, steps: pd.DataFrame, fpr: float = 0.01) -> tuple[dict, pd.DataFrame]:
    """One model, the same rules as every other: threshold from normal val at `fpr`, then all test views.
    Returns (one row for the comparison table, the per-phase table)."""
    thr = threshold_at_fpr(val_scores, fpr)
    y = meta["attack"].to_numpy()
    phases = phase_detection(meta, steps, test_scores, thr)
    fa = false_alarms_per_day(meta, test_scores, thr)
    row = {"model": name, **window_metrics(y, test_scores, thr),
           "phases_caught": f"{int(phases['caught'].sum())}/{len(phases)}",
           "false_alarms_per_day": float(fa.mean())}
    return row, phases















# ---- end
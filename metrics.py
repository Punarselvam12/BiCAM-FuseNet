from .config import CHEXPERT_LABELS, PATHOLOGY_LABELS
"""Evaluation metrics (Section 4.4, Eqs. 49-53) — all computed on valid (mask == 1) annotations only."""
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray,
                    threshold: float = 0.5, class_names: List[str] = CHEXPERT_LABELS,
                    subset: Optional[List[str]] = None) -> Dict:
    """probs/labels/mask: (n_samples, C). `subset` restricts macro/micro averages to those classes."""
    idx = [class_names.index(c) for c in (subset or class_names)]
    preds = (probs >= threshold).astype(np.int64)
    per_class = {}
    tp_s = fp_s = fn_s = tn_s = 0
    pooled_p, pooled_y = [], []
    for c in idx:
        v = mask[:, c] > 0
        y, p, yhat = labels[v, c].astype(int), probs[v, c], preds[v, c]
        tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
        fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
        per_class[class_names[c]] = {
            "auc": auc,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),       # Eq. (50)
            "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),                      # Eq. (52)
            "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),                      # Eq. (53)
            "accuracy": (tp + tn) / max(1, len(y)),
            "n_valid": int(v.sum()), "n_pos": int(y.sum()),
        }
        tp_s += tp; fp_s += fp; fn_s += fn; tn_s += tn
        pooled_p.append(p); pooled_y.append(y)

    nanmean = lambda k: float(np.nanmean([per_class[n][k] for n in per_class]))
    py, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)
    return {
        "auc_macro": nanmean("auc"),                                                            # Eq. (49)
        "auc_micro": float(roc_auc_score(py, pp)) if 0 < py.sum() < len(py) else float("nan"),
        "f1_macro": nanmean("f1"),
        "f1_micro": 2 * tp_s / max(1, 2 * tp_s + fp_s + fn_s),                                  # Eq. (51)
        "sensitivity_macro": nanmean("sensitivity"),
        "specificity_macro": nanmean("specificity"),
        "accuracy": (tp_s + tn_s) / max(1, tp_s + tn_s + fp_s + fn_s),   # over all valid annotations
        "per_class": per_class,
    }


def full_report(probs, labels, mask, threshold=0.5) -> Dict:
    return {"all_14": compute_metrics(probs, labels, mask, threshold),
            "pathology_12": compute_metrics(probs, labels, mask, threshold, subset=PATHOLOGY_LABELS)}


def masked_accuracy(probs, labels, mask, threshold=0.5) -> float:
    v = mask > 0
    return float(((probs[v] >= threshold) == (labels[v] > 0.5)).mean()) if v.any() else float("nan")

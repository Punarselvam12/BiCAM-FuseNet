from .config import PATHOLOGY_LABELS
"""Figures for Section 5 (performance, ablation, modality contribution, training curves, interpretability)."""
import os
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.show(); plt.close(fig)


def metric_bars(results: Dict[str, Dict], path: str,
                metrics=("auc_macro", "auc_micro", "f1_macro", "f1_micro", "accuracy", "sensitivity_macro", "specificity_macro")):
    """Fig. 5 / Fig. 7: grouped bars, one group per metric, one bar per model."""
    names = list(results); x = np.arange(len(metrics)); w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, n in enumerate(names):
        ax.bar(x + i * w, [results[n]["all_14"][m] for m in metrics], w, label=n)
    ax.set_xticks(x + w * (len(names) - 1) / 2); ax.set_xticklabels(metrics, rotation=20)
    ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=3); ax.set_ylabel("score")
    _save(fig, path)


def per_class_auc(results: Dict[str, Dict], path: str, classes: List[str] = PATHOLOGY_LABELS):
    """Fig. 6 / Fig. 12: per-pathology AUC-ROC."""
    names = list(results); x = np.arange(len(classes)); w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, n in enumerate(names):
        pc = results[n]["pathology_12"]["per_class"]
        ax.bar(x + i * w, [pc.get(c, {}).get("auc", np.nan) for c in classes], w, label=n)
    ax.set_xticks(x + w * (len(names) - 1) / 2); ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_ylim(0.5, 1); ax.set_ylabel("AUC-ROC"); ax.legend(fontsize=8)
    _save(fig, path)


def heatmap(results: Dict[str, Dict], path: str, metrics=("auc_macro", "f1_macro", "accuracy")):
    """Fig. 9(a)."""
    M = np.array([[results[n]["all_14"][m] for m in metrics] for n in results])
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(results) + 1.5))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels(metrics)
    ax.set_yticks(range(len(results))); ax.set_yticklabels(list(results))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im); _save(fig, path)


def relative_drop(results: Dict[str, Dict], full_key: str, path: str, metric="auc_macro"):
    """Fig. 8: relative reduction vs the full model."""
    base = results[full_key]["all_14"][metric]
    names = [n for n in results if n != full_key]
    drops = [100 * (base - results[n]["all_14"][metric]) / base for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names, drops); ax.set_xlabel(f"relative {metric} reduction (%)")
    _save(fig, path)


def unimodal_gain(results: Dict[str, Dict], fused: str, img: str, txt: str, out_dir: str, classes=PATHOLOGY_LABELS):
    """Fig. 13 (absolute AUC gain over best unimodal) and Fig. 14 (relative error reduction)."""
    auc = lambda k, c: results[k]["pathology_12"]["per_class"][c]["auc"]
    gain, err = [], []
    for c in classes:
        best = max(auc(img, c), auc(txt, c)); f = auc(fused, c)
        gain.append(f - best); err.append(100 * ((1 - best) - (1 - f)) / max(1e-8, 1 - best))
    for vals, name, lab in ((gain, "fig13_abs_auc_gain.png", "absolute AUC gain"),
                            (err, "fig14_rel_error_reduction.png", "relative AUC-error reduction (%)")):
        fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(classes, vals); ax.set_ylabel(lab)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); _save(fig, os.path.join(out_dir, name))


def modality_contribution_plot(mc: Dict, out_dir: str):
    """Fig. 10 (gate values, attention shares) and Fig. 11(a) (gate vs ITT share)."""
    cls = list(mc)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    if all("mean_gate" in mc[c] for c in cls):
        ax[0].bar(cls, [mc[c]["mean_gate"] for c in cls]); ax[0].axhline(0.5, ls="--", c="k")
        ax[0].set_ylabel("mean gate value")
    if all("itt_share" in mc[c] for c in cls):
        itt = np.array([mc[c]["itt_share"] for c in cls])
        ax[1].bar(cls, itt, label="ITT"); ax[1].bar(cls, 1 - itt, bottom=itt, label="TTI"); ax[1].legend()
        ax[1].set_ylabel("normalised attention share")
    for a in ax: plt.setp(a.get_xticklabels(), rotation=35, ha="right")
    _save(fig, os.path.join(out_dir, "fig10_modality_contribution.png"))
    if all("mean_gate" in mc[c] and "itt_share" in mc[c] for c in cls):
        g = [mc[c]["mean_gate"] for c in cls]; s = [mc[c]["itt_share"] for c in cls]
        fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(g, s)
        for c, xg, ys in zip(cls, g, s): ax.annotate(c, (xg, ys), fontsize=7)
        r = np.corrcoef(g, s)[0, 1] if len(cls) > 2 else float("nan")
        ax.set_xlabel("mean gate"); ax.set_ylabel("ITT share"); ax.set_title(f"Pearson r = {r:.2f}")
        _save(fig, os.path.join(out_dir, "fig11_gate_vs_attention.png"))


def training_curves(history: List[Dict], path: str):
    """Fig. 15."""
    e = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(e, [h["train_acc"] for h in history], label="train"); ax[0].plot(e, [h["val_acc"] for h in history], label="val")
    ax[0].set_title("accuracy"); ax[0].legend()
    ax[1].plot(e, [h["train_loss"] for h in history], label="train"); ax[1].plot(e, [h["val_loss"] for h in history], label="val")
    ax[1].set_title("masked BCE loss"); ax[1].legend()
    for a in ax: a.set_xlabel("epoch")
    _save(fig, path)


def saliency_overlay(image: np.ndarray, cam: np.ndarray, path: str, title: str = ""):
    """Fig. 16."""
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(image, cmap="gray"); ax[0].set_title("radiograph")
    ax[1].imshow(image, cmap="gray"); ax[1].imshow(cam, cmap="jet", alpha=0.45); ax[1].set_title(title)
    for a in ax: a.axis("off")
    _save(fig, path)


def attention_plot(att: Dict, image: np.ndarray, path: str, words: List[str]):
    """Fig. 17: (a) ITT maps for selected tokens, (b) TTI attention received per token."""
    toks = att["tokens"]
    sel = [i for i, t in enumerate(toks) if t.strip("#") in words][:4] or list(range(1, min(5, len(toks))))
    n = len(sel) + (1 if "tti_token_received" in att else 0)
    fig, ax = plt.subplots(1, n, figsize=(4 * n, 4))
    ax = np.atleast_1d(ax)
    for k, i in enumerate(sel):
        if "itt" not in att: break
        m = att["itt"][i]; S = image.shape[0]
        up = np.kron(m, np.ones((S // m.shape[0], S // m.shape[1])))
        ax[k].imshow(image, cmap="gray"); ax[k].imshow(up, cmap="jet", alpha=0.45); ax[k].set_title(f"ITT: '{toks[i]}'"); ax[k].axis("off")
    if "tti_token_received" in att:
        r = att["tti_token_received"]; top = np.argsort(r)[::-1][:15]
        ax[-1].barh([toks[i] for i in top][::-1], r[top][::-1]); ax[-1].set_title("TTI: attention received")
    _save(fig, path)


def shap_bar(res: Dict, path: str, top: int = 10):
    """Fig. 18(a)."""
    order = np.argsort(np.abs(res["shap"]))[::-1][:top]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([res["words"][i] for i in order][::-1], res["shap"][order][::-1])
    ax.set_xlabel("Shapley value (Δ probability)")
    _save(fig, path)

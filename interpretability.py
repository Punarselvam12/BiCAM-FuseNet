from .config import CHEXPERT_LABELS, PATHOLOGY_LABELS
"""Modality contribution (Sec. 5.3) and interpretability (Sec. 5.5) utilities."""
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# 5.3 Modality contribution: mean gate value and normalised ITT / TTI attention share
# --------------------------------------------------------------------------------------
def modality_contribution(pred: Dict[str, np.ndarray], classes: List[str] = PATHOLOGY_LABELS) -> Dict:
    """Averages per-sample statistics over test studies that are *positive* for each pathology.

    gate      : mean of G (Eq. 38) — G weights F1 = F_{Img->Text}; following the paper, higher
                values are read as heavier weighting of image-conditioned features.
    itt_share : ||A_ITT|| / (||A_ITT|| + ||A_TTI||) where A is the last cross-attention output
                magnitude of each direction; tti_share = 1 - itt_share.
    """
    out = {}
    for c in classes:
        j = CHEXPERT_LABELS.index(c)
        sel = (pred["mask"][:, j] > 0) & (pred["labels"][:, j] > 0.5)
        if not sel.any():
            continue
        rec = {"n": int(sel.sum())}
        if "gate" in pred:
            rec["mean_gate"] = float(pred["gate"][sel].mean())
        if "itt_mag" in pred and "tti_mag" in pred:
            s = pred["itt_mag"][sel] / (pred["itt_mag"][sel] + pred["tti_mag"][sel] + 1e-8)
            rec["itt_share"], rec["tti_share"] = float(s.mean()), float(1 - s.mean())
        out[c] = rec
    return out


# --------------------------------------------------------------------------------------
# 5.5.1 Grad-CAM-style saliency on ViT patch tokens
# --------------------------------------------------------------------------------------
def token_gradcam(model, batch, class_idx: int) -> np.ndarray:
    """Returns (B, H, W) saliency maps in [0, 1]. Uses gradients of the class logit w.r.t. F_img tokens."""
    model.eval()
    feats = {}

    def hook(_, __, output):
        output.retain_grad(); feats["f"] = output

    h = model.image_encoder.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out = model(batch)
            model.zero_grad(set_to_none=True)
            out["logits"][:, class_idx].sum().backward()
    finally:
        h.remove()
    f, g = feats["f"], feats["f"].grad                         # B x N x d
    cam = F.relu((g * f).sum(-1))                              # B x N
    n = int(cam.size(1) ** 0.5)
    cam = cam.view(-1, 1, n, n)
    S = batch["image"].shape[-1]
    cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.flatten(1).min(1)[0][:, None, None]
    cam = cam / (cam.flatten(1).max(1)[0][:, None, None] + 1e-8)
    return cam.detach().cpu().numpy()


# --------------------------------------------------------------------------------------
# 5.5.2 Cross-modal attention maps
# --------------------------------------------------------------------------------------
@torch.no_grad()
def cross_attention_maps(model, batch, tokenizer, sample: int = 0) -> Dict:
    """ITT: for each text token, attention over the 14x14 patch grid.
    TTI: for each text token, total attention it receives from image patches."""
    model.eval()
    out = model(batch, need_weights=True)
    L = int(batch["attention_mask"][sample].sum())
    tokens = tokenizer.convert_ids_to_tokens(batch["input_ids"][sample, :L].tolist())
    res = {"tokens": tokens}
    if out.get("itt_weights") is not None:
        w = out["itt_weights"][sample, :L]                    # T x N
        n = int(w.size(1) ** 0.5)
        res["itt"] = w.view(L, n, n).float().cpu().numpy()
    if out.get("tti_weights") is not None:
        w = out["tti_weights"][sample, :, :L]                 # N x T
        res["tti_patch_by_token"] = w.float().cpu().numpy()
        res["tti_token_received"] = w.sum(0).float().cpu().numpy()
    return res


# --------------------------------------------------------------------------------------
# 5.5.3 Token-level Shapley values (permutation-sampling SHAP over whole words)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def token_shap(model, batch, tokenizer, class_idx: int, sample: int = 0, n_perm: int = 64, seed: int = 0) -> Dict:
    """Monte-Carlo Shapley estimate for each word in the report (word-pieces grouped).
    Absent words are replaced by [MASK]; image is held fixed. Value = sigmoid(logit_c)."""
    model.eval()
    rng = np.random.default_rng(seed)
    one = {k: (v[sample:sample + 1] if torch.is_tensor(v) else v) for k, v in batch.items()}
    ids = one["input_ids"][0].clone()
    L = int(one["attention_mask"][0].sum())
    toks = tokenizer.convert_ids_to_tokens(ids[:L].tolist())
    special = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}
    words, spans = [], []
    for i, t in enumerate(toks):
        if t in special:
            continue
        if t.startswith("##") and spans:
            spans[-1].append(i); words[-1] += t[2:]
        else:
            spans.append([i]); words.append(t)
    W = len(words)
    mask_id = tokenizer.mask_token_id

    def value(present: np.ndarray) -> float:
        x = ids.clone()
        for w, keep in enumerate(present):
            if not keep:
                x[spans[w]] = mask_id
        b = dict(one); b["input_ids"] = x[None]
        return torch.sigmoid(model(b)["logits"][0, class_idx].float()).item()

    phi = np.zeros(W)
    for _ in range(n_perm):
        order = rng.permutation(W)
        present = np.zeros(W, dtype=bool)
        prev = value(present)
        for w in order:
            present[w] = True
            cur = value(present)
            phi[w] += cur - prev
            prev = cur
    phi /= n_perm
    return {"words": words, "shap": phi, "base": value(np.zeros(W, bool)), "full": value(np.ones(W, bool))}

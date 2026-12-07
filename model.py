from .config import Config
"""BiCAM-FuseNet (Section 3).

  Text  : frozen ClinicalBERT -> BiLSTM                             (3.2, Eqs. 1-8)
  Image : patch flatten -> linear embed + learned PE -> ResNet-PE -> pre-norm ViT  (3.3, Eqs. 9-25)
  Fusion: bidirectional cross-modal attention (L layers)            (3.4.1, Eqs. 26-35)
          token alignment -> gated fusion -> post-fusion LN/FFN     (3.4.2, Eqs. 36-42)
  Head  : mean pool -> FC+ReLU -> linear -> sigmoid (14 labels)     (3.5, Eqs. 43-45)
"""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# Text modality encoder
# ======================================================================================
class TextEncoder(nn.Module):
    def __init__(self, cfg: Config, bert: Optional[nn.Module] = None):
        super().__init__()
        if bert is None:
            from transformers import AutoModel
            bert = AutoModel.from_pretrained(cfg.text_model_name)
        self.bert = bert
        d_b = self.bert.config.hidden_size
        if cfg.freeze_text_backbone:                        # feature-extraction mode (3.2.1)
            for p in self.bert.parameters():
                p.requires_grad = False
        self.use_bilstm = cfg.use_bilstm
        if cfg.use_bilstm:                                  # Eqs. (6)-(8)
            self.bilstm = nn.LSTM(d_b, cfg.lstm_hidden, batch_first=True, bidirectional=True)
            out_dim = 2 * cfg.lstm_hidden
        else:
            out_dim = d_b
        self.proj = nn.Identity() if out_dim == cfg.d_model else nn.Linear(out_dim, cfg.d_model)
        self.frozen = cfg.freeze_text_backbone

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        if self.frozen:
            self.bert.eval()                                # no dropout in frozen backbone
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            e_text = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                               token_type_ids=token_type_ids).last_hidden_state   # Eq. (5): T x d_b
        h = e_text
        if self.use_bilstm:
            lengths = attention_mask.sum(1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.bilstm(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        h = self.proj(h)
        return h * attention_mask.unsqueeze(-1).to(h.dtype)   # F_text^[m] : B x T x d


# ======================================================================================
# Image modality encoder
# ======================================================================================
class PatchEmbedding(nn.Module):
    """Eqs. (9)-(14): flatten P x P patches, shared linear projection, learned positional embedding."""
    def __init__(self, cfg: Config):
        super().__init__()
        self.P = cfg.patch_size
        self.N = (cfg.image_size // cfg.patch_size) ** 2
        self.linear = nn.Linear(self.P * self.P * cfg.in_channels, cfg.d_model)     # W_e, b_e
        self.pos = nn.Parameter(torch.zeros(1, self.N, cfg.d_model))                # p_i^(init)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.use_learned = cfg.pos_encoding in ("resnet", "learned")

    def forward(self, x):                                   # x: B x C x H x W
        patches = F.unfold(x, kernel_size=self.P, stride=self.P)   # B x (P^2 C) x N
        z = self.linear(patches.transpose(1, 2))            # B x N x d
        return z + self.pos if self.use_learned else z


class ResNetPositionalEncoding(nn.Module):
    """Eqs. (15)-(17): L_r residual blocks of Conv1D(k, stride 1, same padding) -> BN -> ReLU over the patch axis."""
    def __init__(self, d: int, n_blocks: int, k: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(d, d, k, stride=1, padding=k // 2), nn.BatchNorm1d(d), nn.ReLU(inplace=True))
            for _ in range(n_blocks)])

    def forward(self, z):                                   # B x N x d
        z = z.transpose(1, 2)
        for blk in self.blocks:
            z = z + blk(z)
        return z.transpose(1, 2)


def sinusoidal_table(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe.unsqueeze(0)


class ImageEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = PatchEmbedding(cfg)
        self.mode = cfg.pos_encoding
        if self.mode == "resnet":
            self.resnet_pe = ResNetPositionalEncoding(cfg.d_model, cfg.resnet_pe_blocks, cfg.resnet_pe_kernel)
        elif self.mode == "sinusoidal":
            self.register_buffer("sin_pe", sinusoidal_table(self.embed.N, cfg.d_model), persistent=False)
        # Eqs. (18)-(24): pre-norm Transformer encoder, ReLU FFN
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout,
                                           activation="relu", batch_first=True, norm_first=True)
        self.vit = nn.TransformerEncoder(layer, cfg.vit_layers, enable_nested_tensor=False)

    def forward(self, x):
        z = self.embed(x)
        if self.mode == "resnet":
            z = self.resnet_pe(z)
        elif self.mode == "sinusoidal":
            z = z + self.sin_pe
        return self.vit(z)                                  # F_img^[n] : B x N x d  (Eq. 25)


# ======================================================================================
# Bidirectional cross-modal attention
# ======================================================================================
class FFN(nn.Module):
    def __init__(self, d, d_ff, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(inplace=True), nn.Dropout(p), nn.Linear(d_ff, d), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class CrossAttentionLayer(nn.Module):
    """Eqs. (26)-(30) / (31)-(35):
        Q = LN(F); A = MHAttn(Q, KV, KV); H = F + A; Z = LN(H); F' = Z + FFN(Z)
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_q = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.drop = nn.Dropout(cfg.dropout)
        self.ln_h = nn.LayerNorm(cfg.d_model)
        self.ffn = FFN(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, q_seq, kv_seq, kv_padding_mask=None, need_weights=False):
        a, w = self.attn(self.ln_q(q_seq), kv_seq, kv_seq, key_padding_mask=kv_padding_mask,
                         need_weights=need_weights, average_attn_weights=True)
        a = self.drop(a)
        h = q_seq + a
        z = self.ln_h(h)
        return z + self.ffn(z), a, w


class BidirectionalCrossAttention(nn.Module):
    """Two independent branches with separate weights (W_Q,W_K,W_V and W'_Q,W'_K,W'_V).
    ITT: text queries attend to image tokens -> F_{Img->Text} (T x d)
    TTI: image queries attend to text tokens -> F_{Text->Img} (N x d)
    Keys/values at every layer are the encoder outputs F_img^[n] / F_text^[m] (Eqs. 26, 31).
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.mode = cfg.attention_mode
        self.itt = nn.ModuleList([CrossAttentionLayer(cfg) for _ in range(cfg.cross_layers)]) if self.mode in ("bi", "itt") else None
        self.tti = nn.ModuleList([CrossAttentionLayer(cfg) for _ in range(cfg.cross_layers)]) if self.mode in ("bi", "tti") else None

    def forward(self, f_img, f_text, text_mask, need_weights=False):
        pad = text_mask == 0
        out = {"itt_weights": None, "tti_weights": None, "itt_attn_out": None, "tti_attn_out": None}
        f1 = f_text
        if self.itt is not None:
            for layer in self.itt:
                f1, a, w = layer(f1, f_img, None, need_weights)
            out["itt_weights"], out["itt_attn_out"] = w, a          # last layer: B x T x N
        f2 = f_img
        if self.tti is not None:
            for layer in self.tti:
                f2, a, w = layer(f2, f_text, pad, need_weights)
            out["tti_weights"], out["tti_attn_out"] = w, a          # last layer: B x N x T
        out["f1"], out["f2"] = f1, f2
        return out


# ======================================================================================
# Token alignment + gated fusion
# ======================================================================================
def resample_tokens(x: torch.Tensor, length: int) -> torch.Tensor:
    """Linear interpolation along the token axis: B x L x d -> B x length x d."""
    if x.size(1) == length:
        return x
    return F.interpolate(x.transpose(1, 2), size=length, mode="linear", align_corners=True).transpose(1, 2)


def align_tokens(f1, f2, text_mask, M: int, method: str):
    """Eq. (36): bring F1 (text-indexed, T) and F2 (image-indexed, N) to a shared length M = max(T, N).

    interp : each sample's *valid* text tokens and the N image tokens are linearly upsampled to M,
             so every one of the M positions carries real content from both branches (no padding).
    pad    : image tokens are zero-padded to M; returns a pooling mask (valid text positions).
    """
    if method == "interp":
        f1_al = torch.stack([resample_tokens(f1[b:b + 1, : int(text_mask[b].sum().clamp(min=1))], M)[0]
                             for b in range(f1.size(0))])
        f2_al = resample_tokens(f2, M)
        return f1_al, f2_al, None
    if method == "pad":
        f1_al = F.pad(f1, (0, 0, 0, M - f1.size(1)))
        f2_al = F.pad(f2, (0, 0, 0, M - f2.size(1)))
        mask = F.pad(text_mask.float(), (0, M - text_mask.size(1)))
        return f1_al, f2_al, mask
    raise ValueError(method)


class GatedFusion(nn.Module):
    """Eqs. (37)-(42)."""
    def __init__(self, cfg: Config):
        super().__init__()
        self.mode = cfg.fusion
        d = cfg.d_model
        if self.mode == "gated":
            self.gate = nn.Linear(2 * d, d)                 # W_g in R^{d x 2d}, b_g
        elif self.mode == "concat":
            self.proj = nn.Linear(2 * d, d)
        self.ln = nn.LayerNorm(d)
        self.ffn = FFN(d, cfg.d_ff, cfg.dropout)

    def forward(self, f1, f2):
        g = None
        if self.mode == "gated":
            g = torch.sigmoid(self.gate(torch.cat([f1, f2], -1)))     # Eq. (38)
            fused = g * f1 + (1 - g) * f2                             # Eq. (39)
        elif self.mode == "concat":
            fused = self.proj(torch.cat([f1, f2], -1))
        else:  # "sum"
            fused = 0.5 * (f1 + f2)
        joint = fused + self.ffn(self.ln(fused))                      # Eqs. (40)-(42)
        return joint, g


class PredictionHead(nn.Module):
    """Eqs. (44)-(45). Returns logits; sigmoid is applied in the loss / at inference."""
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cfg.d_model, cfg.head_hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(cfg.dropout), nn.Linear(cfg.head_hidden, cfg.num_classes))

    def forward(self, f):
        return self.net(f)


def masked_mean(x, mask=None):
    if mask is None:
        return x.mean(1)                                    # Eq. (43)
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


# ======================================================================================
# Full model
# ======================================================================================
class BiCAMFuseNet(nn.Module):
    def __init__(self, cfg: Config, bert: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        self.n_img = (cfg.image_size // cfg.patch_size) ** 2
        self.image_encoder = ImageEncoder(cfg) if cfg.modality in ("multi", "image") else None
        self.text_encoder = TextEncoder(cfg, bert) if cfg.modality in ("multi", "text") else None

        if cfg.modality == "multi":
            if cfg.fusion in ("gated", "concat", "sum"):
                self.cross = BidirectionalCrossAttention(cfg)
                self.fusion = GatedFusion(cfg)
                self.head = PredictionHead(cfg)
            elif cfg.fusion == "early":
                # Early fusion: one shared joint sequence, no cross-modal attention branches
                self.type_emb = nn.Parameter(torch.zeros(2, cfg.d_model))
                self.ln = nn.LayerNorm(cfg.d_model)
                self.ffn = FFN(cfg.d_model, cfg.d_ff, cfg.dropout)
                self.head = PredictionHead(cfg)
            elif cfg.fusion == "late":
                # Late fusion: independent unimodal heads, probabilities averaged at the decision level
                self.head_img, self.head_txt = PredictionHead(cfg), PredictionHead(cfg)
            else:
                raise ValueError(cfg.fusion)
        else:
            self.head = PredictionHead(cfg)

    # ------------------------------------------------------------------
    def encode(self, batch):
        f_img = self.image_encoder(batch["image"]) if self.image_encoder is not None else None
        f_txt = (self.text_encoder(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
                 if self.text_encoder is not None else None)
        return f_img, f_txt

    def forward(self, batch: Dict[str, torch.Tensor], need_weights: bool = False, return_features: bool = False):
        cfg = self.cfg
        tmask = batch["attention_mask"]
        f_img, f_txt = self.encode(batch)
        out = {"f_img": f_img} if return_features else {}

        if cfg.modality == "image":
            out["logits"] = self.head(f_img.mean(1));  return out
        if cfg.modality == "text":
            out["logits"] = self.head(masked_mean(f_txt, tmask));  return out

        if cfg.fusion == "late":
            p = 0.5 * (torch.sigmoid(self.head_img(f_img.mean(1))) + torch.sigmoid(self.head_txt(masked_mean(f_txt, tmask))))
            out["logits"] = torch.logit(p.clamp(1e-6, 1 - 1e-6));  return out
        if cfg.fusion == "early":
            seq = torch.cat([f_img + self.type_emb[0], f_txt + self.type_emb[1]], 1)
            mask = torch.cat([torch.ones(f_img.shape[:2], device=seq.device), tmask.float()], 1)
            seq = seq + self.ffn(self.ln(seq))
            out["logits"] = self.head(masked_mean(seq, mask));  return out

        x = self.cross(f_img, f_txt, tmask, need_weights=need_weights)
        M = max(tmask.size(1), self.n_img)                                   # M = max(T, N)
        f1, f2, pool_mask = align_tokens(x["f1"], x["f2"], tmask, M, cfg.align_method)
        joint, g = self.fusion(f1, f2)
        f_agg = masked_mean(joint, pool_mask)                                # Eq. (43)
        out["logits"] = self.head(f_agg)
        if g is not None:
            out["gate"] = masked_mean(g.mean(-1, keepdim=True), pool_mask).squeeze(-1)   # per-sample mean gate
        if need_weights:
            out["itt_weights"], out["tti_weights"] = x["itt_weights"], x["tti_weights"]
            # Directional attention magnitude (for modality-contribution analysis)
            for k in ("itt", "tti"):
                a = x[f"{k}_attn_out"]
                if a is None:
                    out[f"{k}_mag"] = None
                elif k == "itt":
                    out[f"{k}_mag"] = masked_mean(a.norm(dim=-1, keepdim=True), tmask).squeeze(-1)
                else:
                    out[f"{k}_mag"] = a.norm(dim=-1).mean(1)
        return out


# ======================================================================================
# Loss — Eq. (46): masked binary cross-entropy
# ======================================================================================
def masked_bce(logits, labels, mask):
    """Returns None if the batch has no valid annotation (batch is skipped, Sec. 3.5)."""
    denom = mask.sum()
    if denom == 0:
        return None
    loss = F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="none")
    return (loss * mask).sum() / denom


def build_model(cfg: Config, bert=None) -> nn.Module:
    return BiCAMFuseNet(cfg, bert)


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train

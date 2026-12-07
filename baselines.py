from .config import Config
from .model import *
"""Comparison baselines (Section 4.3): ConVIRT, MedViLL, BioViL, MEHR-Attn.

These are compact *re-implementations in the style of* each method, adapted to the same
14-label masked-BCE classification task, inputs and data loaders as BiCAM-FuseNet.
For paper-grade comparisons, initialise them from the authors' released weights where
available (BioViL: microsoft/BiomedVLP-CXR-BERT-specialized + its ResNet-50 image model;
MedViLL: github.com/SuperSupermoon/MedViLL; ConVIRT: contrastive pre-training below).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def _resnet50_gray(pretrained: bool = False):
    m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    w = m.conv1.weight.sum(1, keepdim=True)                     # 3 -> 1 channel
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.conv1.weight.data = w
    return nn.Sequential(*list(m.children())[:-2])              # B x 2048 x 7 x 7


def _bert(cfg: Config, bert=None, name=None, freeze=False):
    if bert is None:
        from transformers import AutoModel
        bert = AutoModel.from_pretrained(name or cfg.text_model_name, trust_remote_code=True)
    if freeze:
        for p in bert.parameters(): p.requires_grad = False
    return bert


def info_nce(a, b, tau=0.1, lam=0.75):
    """ConVIRT bidirectional contrastive loss."""
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.t() / tau
    t = torch.arange(a.size(0), device=a.device)
    return lam * F.cross_entropy(logits, t) + (1 - lam) * F.cross_entropy(logits.t(), t)


class ConVIRT(nn.Module):
    """ResNet-50 + BERT dual encoder with contrastive objective; classification on concatenated projections."""
    def __init__(self, cfg: Config, bert=None, contrastive_weight: float = 0.5, pretrained_cnn=False):
        super().__init__()
        self.cnn, self.bert = _resnet50_gray(pretrained_cnn), _bert(cfg, bert)
        self.pi = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU(), nn.Linear(1024, 512))
        self.pt = nn.Sequential(nn.Linear(self.bert.config.hidden_size, 1024), nn.ReLU(), nn.Linear(1024, 512))
        self.head = nn.Sequential(nn.Linear(1024, cfg.head_hidden), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.head_hidden, cfg.num_classes))
        self.cw = contrastive_weight

    def forward(self, batch, **_):
        v = self.pi(self.cnn(batch["image"]).mean((2, 3)))
        h = self.bert(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        t = self.pt(masked_mean(h, batch["attention_mask"]))
        out = {"logits": self.head(torch.cat([v, t], -1))}
        if self.training and self.cw > 0:
            out["aux_loss"] = self.cw * info_nce(v, t)
        return out


class MedViLL(nn.Module):
    """Single-stream vision-language BERT: ResNet-50 grid features (49 tokens) + text tokens in one encoder."""
    def __init__(self, cfg: Config, bert=None, pretrained_cnn=False):
        super().__init__()
        self.cnn, self.bert = _resnet50_gray(pretrained_cnn), _bert(cfg, bert)
        d = self.bert.config.hidden_size
        self.vproj = nn.Linear(2048, d)
        self.vpos = nn.Parameter(torch.zeros(1, 49, d))
        self.head = PredictionHead(cfg) if d == cfg.d_model else nn.Linear(d, cfg.num_classes)

    def forward(self, batch, **_):
        v = self.vproj(self.cnn(batch["image"]).flatten(2).transpose(1, 2)) + self.vpos
        emb = self.bert.embeddings
        ids = batch["input_ids"]
        t = emb(input_ids=ids, token_type_ids=torch.zeros_like(ids))
        v = v + emb.token_type_embeddings(torch.ones(v.shape[:2], dtype=torch.long, device=v.device))
        cls, rest = t[:, :1], t[:, 1:]
        x = torch.cat([cls, v, rest], 1)
        m = torch.cat([batch["attention_mask"][:, :1], torch.ones(v.shape[:2], device=v.device, dtype=batch["attention_mask"].dtype),
                       batch["attention_mask"][:, 1:]], 1)
        ext = (1.0 - m[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        h = x
        for layer in self.bert.encoder.layer:
            o = layer(h, attention_mask=ext)
            h = o[0] if isinstance(o, tuple) else o
        return {"logits": self.head(h[:, 0])}


class BioViL(nn.Module):
    """Dual encoder (ViT image + CXR-BERT text), global projections + concat classifier, optional alignment loss."""
    def __init__(self, cfg: Config, bert=None, text_name="microsoft/BiomedVLP-CXR-BERT-specialized", contrastive_weight=0.5):
        super().__init__()
        from dataclasses import replace
        self.img = ImageEncoder(replace(cfg, pos_encoding="learned"))
        self.bert = _bert(cfg, bert, text_name)
        dt = self.bert.config.hidden_size
        self.pi, self.pt = nn.Linear(cfg.d_model, 128), nn.Linear(dt, 128)
        self.head = nn.Sequential(nn.Linear(cfg.d_model + dt, cfg.head_hidden), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.head_hidden, cfg.num_classes))
        self.cw = contrastive_weight

    def forward(self, batch, **_):
        v = self.img(batch["image"]).mean(1)
        t = self.bert(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state[:, 0]
        out = {"logits": self.head(torch.cat([v, t], -1))}
        if self.training and self.cw > 0:
            out["aux_loss"] = self.cw * info_nce(self.pi(v), self.pt(t), tau=0.5, lam=0.5)
        return out


class MEHRAttn(nn.Module):
    """Region-aware multi-head attention (text->image regions) + multi-head gated fusion unit."""
    def __init__(self, cfg: Config, bert=None, pretrained_cnn=False):
        super().__init__()
        self.cnn, self.bert = _resnet50_gray(pretrained_cnn), _bert(cfg, bert, freeze=True)
        d, self.h = cfg.d_model, cfg.n_heads
        self.vproj = nn.Linear(2048, d); self.tproj = nn.Linear(self.bert.config.hidden_size, d)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.gate = nn.Linear(2 * d, d)
        self.ln, self.ffn = nn.LayerNorm(d), FFN(d, cfg.d_ff, cfg.dropout)
        self.head = PredictionHead(cfg)

    def forward(self, batch, **_):
        v = self.vproj(self.cnn(batch["image"]).flatten(2).transpose(1, 2))            # B x 49 x d
        t = self.tproj(self.bert(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state)
        a, _ = self.attn(t, v, v)                                                       # text attends to regions
        tg, ag = masked_mean(t, batch["attention_mask"]), masked_mean(a, batch["attention_mask"])
        B, d = tg.shape
        g = torch.sigmoid(self.gate(torch.cat([tg, ag], -1))).view(B, self.h, d // self.h)   # per-head gates
        fused = (g * tg.view(B, self.h, -1) + (1 - g) * ag.view(B, self.h, -1)).reshape(B, d)
        fused = fused + self.ffn(self.ln(fused))
        return {"logits": self.head(fused)}


BASELINES = {"convirt": ConVIRT, "medvill": MedViLL, "biovil": BioViL, "mehr_attn": MEHRAttn}

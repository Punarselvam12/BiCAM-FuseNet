"""Configuration for BiCAM-FuseNet (values from Table 3 of the paper)."""
from dataclasses import dataclass, field, asdict
from typing import List
import json

# 14 CheXpert observation categories (Section 4.2.3) — order matches mimic-cxr-2.0.0-chexpert.csv
CHEXPERT_LABELS: List[str] = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]
# The 12 pathology-related categories used for pathology-wise comparison
PATHOLOGY_LABELS: List[str] = [l for l in CHEXPERT_LABELS if l not in ("No Finding", "Support Devices")]


@dataclass
class Config:
    # ---------------- data ----------------
    mimic_jpg_root: str = "data/mimic-cxr-jpg/2.0.0"      # contains files/, split / chexpert / metadata csv.gz
    mimic_reports_root: str = "data/mimic-cxr-reports"    # contains files/pXX/pXXXXXXXX/sXXXXXXXX.txt
    views: List[str] = field(default_factory=lambda: ["PA", "AP"])  # frontal views (set [] for all)
    image_size: int = 224
    img_mean: float = 0.0          # global z-score stats; computed by scripts/compute_stats.py
    img_std: float = 1.0
    hflip_p: float = 0.5
    rotation_deg: float = 10.0
    max_text_len: int = 512        # T
    num_workers: int = 8

    # ---------------- model ----------------
    text_model_name: str = "emilyalsentzer/Bio_ClinicalBERT"
    freeze_text_backbone: bool = True   # ClinicalBERT used in feature-extraction mode (Sec 3.2.1)
    d_model: int = 768             # d
    patch_size: int = 16           # P
    in_channels: int = 1           # grayscale radiographs
    vit_layers: int = 6            # L_v
    n_heads: int = 8
    d_ff: int = 2048
    resnet_pe_blocks: int = 2      # L_r
    resnet_pe_kernel: int = 3      # k
    lstm_hidden: int = 384         # d_h (x2 directions = 768)
    cross_layers: int = 2          # L
    head_hidden: int = 512         # hidden size of prediction-head FC layer
    dropout: float = 0.1
    num_classes: int = 14
    align_method: str = "interp"   # token alignment to M=max(T,N): interp | pad | pool
    masked_pool: bool = True       # ignore padded text positions when mean pooling F_joint

    # ---------------- ablation switches ----------------
    use_bilstm: bool = True
    pos_encoding: str = "resnet"   # resnet | sinusoidal | learned
    attention_mode: str = "bi"     # bi | itt (image->text only) | tti (text->image only)
    fusion: str = "gated"          # gated | concat | sum | early | late
    modality: str = "multi"        # multi | image | text

    # ---------------- optimisation ----------------
    batch_size: int = 16
    lr: float = 2e-5
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    epochs: int = 50
    patience: int = 5
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 42
    threshold: float = 0.5
    output_dir: str = "runs/bicam_fusenet"
    # ---------------- speed controls (0 = unlimited) ----------------
    max_train_samples: int = 0
    max_eval_samples: int = 0
    time_budget_min: float = 0.0   # hard wall-clock limit for training; stops and evaluates best ckpt

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            return cls(**json.load(f))


# Fast preset: whole run (train + test) < 5 minutes. Same architecture, smaller widths/depths,
# shorter inputs, data subset, higher LR, and a hard training time budget.
FAST_PRESET = dict(
    image_size=128, d_model=256, n_heads=4, d_ff=512, vit_layers=2, resnet_pe_blocks=1,
    lstm_hidden=128, cross_layers=1, head_hidden=128, max_text_len=128,
    batch_size=32, lr=3e-4, epochs=3, patience=2, warmup_ratio=0.05,
    max_train_samples=4000, max_eval_samples=1000, time_budget_min=3.5,
)

# Named ablation configurations (Section 5.2 / Fig. 7-9)
ABLATIONS = {
    "full":            dict(),
    "no_bilstm":       dict(use_bilstm=False),
    "sinusoidal_pe":   dict(pos_encoding="sinusoidal"),
    "unidirectional":  dict(attention_mode="tti"),
    "no_gated_fusion": dict(fusion="concat"),
    "early_fusion":    dict(fusion="early"),
    "late_fusion":     dict(fusion="late"),
    "image_only":      dict(modality="image"),
    "text_only":       dict(modality="text"),
}

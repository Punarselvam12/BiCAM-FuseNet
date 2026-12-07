from .config import Config, CHEXPERT_LABELS
"""MIMIC-CXR-JPG + report data pipeline (Sections 4.1-4.2).

Expected layout (PhysioNet, credentialed access):
  <mimic_jpg_root>/mimic-cxr-2.0.0-split.csv.gz
  <mimic_jpg_root>/mimic-cxr-2.0.0-chexpert.csv.gz
  <mimic_jpg_root>/mimic-cxr-2.0.0-metadata.csv.gz
  <mimic_jpg_root>/files/p10/p10000032/s50414267/<dicom_id>.jpg
  <mimic_reports_root>/files/p10/p10000032/s50414267.txt
"""
import os
import re
import random
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# --------------------------------------------------------------------------------------
# Labels: Table 2 — 1 -> (1, mask 1); 0 -> (0, mask 1); -1 -> (0, mask 0); NaN -> (0, mask 0)
# --------------------------------------------------------------------------------------
def encode_labels(row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    raw = row[CHEXPERT_LABELS].to_numpy(dtype=np.float32)
    target = np.where(raw == 1.0, 1.0, 0.0).astype(np.float32)
    mask = np.where((raw == 1.0) | (raw == 0.0), 1.0, 0.0).astype(np.float32)
    return target, mask


# --------------------------------------------------------------------------------------
# Report parsing: keep only FINDINGS and IMPRESSION (Section 4.2.2)
# --------------------------------------------------------------------------------------
_SECTION_RE = re.compile(r"^\s*([A-Z][A-Z /&()-]+):", re.MULTILINE)


def parse_report(text: str) -> Tuple[str, str]:
    """Return (findings, impression) from a free-text MIMIC-CXR report."""
    sections: Dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1).strip().upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[m.end():end]
    clean = lambda s: re.sub(r"\s+", " ", s or "").strip()
    findings = clean(sections.get("FINDINGS", ""))
    impression = clean(sections.get("IMPRESSION", "") or sections.get("CONCLUSION", ""))
    if not findings and not impression:  # fall back to the last paragraph
        paras = [p for p in text.strip().split("\n\n") if p.strip()]
        impression = clean(paras[-1]) if paras else ""
    return findings, impression


def tokenize_report(tokenizer, findings: str, impression: str, max_len: int) -> Dict[str, torch.Tensor]:
    """[CLS] findings [SEP] impression [SEP] + [PAD]...

    Tail truncation that fully preserves IMPRESSION first, then fills the remaining
    budget with FINDINGS (Section 4.2.2). Segment ids: 0 for findings, 1 for impression.
    """
    f_ids = tokenizer.encode(findings, add_special_tokens=False) if findings else []
    i_ids = tokenizer.encode(impression, add_special_tokens=False) if impression else []
    budget = max_len - 3
    i_ids = i_ids[:budget]
    f_ids = f_ids[: max(0, budget - len(i_ids))]
    cls, sep, pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    ids = [cls] + f_ids + [sep] + i_ids + [sep]
    seg = [0] * (len(f_ids) + 2) + [1] * (len(i_ids) + 1)
    attn = [1] * len(ids)
    n_pad = max_len - len(ids)
    ids += [pad] * n_pad
    seg += [0] * n_pad
    attn += [0] * n_pad
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "token_type_ids": torch.tensor(seg, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


# --------------------------------------------------------------------------------------
# Image preprocessing (Section 4.2.1)
# --------------------------------------------------------------------------------------
def preprocess_image(img: Image.Image, cfg: Config, train: bool) -> torch.Tensor:
    if img.format == "JPEG":                                 # decode at reduced scale: ~10x faster for MIMIC JPGs
        img.draft("L", (cfg.image_size * 2, cfg.image_size * 2))
    img = img.convert("L")                                   # 8-bit grayscale
    w, h = img.size
    s = min(w, h)                                            # centre crop to thoracic square
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    img = img.resize((cfg.image_size, cfg.image_size), Image.BILINEAR)
    if train:
        if random.random() < cfg.hflip_p:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        angle = random.uniform(-cfg.rotation_deg, cfg.rotation_deg)
        img = img.rotate(angle, resample=Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - cfg.img_mean) / cfg.img_std                 # global z-score, Eq. (47)
    return torch.from_numpy(arr).unsqueeze(0)                # (1, 224, 224)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
def build_index(cfg: Config) -> pd.DataFrame:
    """One row per radiograph with split, labels and file paths (patient-level official split)."""
    root = cfg.mimic_jpg_root
    split = pd.read_csv(os.path.join(root, "mimic-cxr-2.0.0-split.csv.gz"))
    chex = pd.read_csv(os.path.join(root, "mimic-cxr-2.0.0-chexpert.csv.gz"))
    meta = pd.read_csv(os.path.join(root, "mimic-cxr-2.0.0-metadata.csv.gz"),
                       usecols=["dicom_id", "subject_id", "study_id", "ViewPosition"])
    df = split.merge(meta, on=["dicom_id", "subject_id", "study_id"], how="left")
    df = df.merge(chex, on=["subject_id", "study_id"], how="inner")
    if cfg.views:
        df = df[df["ViewPosition"].isin(cfg.views)]

    subj = df["subject_id"].astype(str)
    rel = "p" + subj.str[:2] + "/p" + subj + "/s" + df["study_id"].astype(str)
    df["image_path"] = root + "/files/" + rel + "/" + df["dicom_id"] + ".jpg"
    df["report_path"] = cfg.mimic_reports_root + "/files/" + rel + ".txt"
    # sanity: patient-level separation between splits
    subj = {s: set(df.loc[df.split == s, "subject_id"]) for s in ("train", "validate", "test")}
    assert not (subj["train"] & subj["test"]) and not (subj["train"] & subj["validate"]) and not (subj["validate"] & subj["test"]), \
        "patient overlap across splits"
    return df.reset_index(drop=True)


class MimicCxrPairs(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, tokenizer, cfg: Config, max_samples: int = 0):
        self.df = df[df["split"] == split].reset_index(drop=True)
        if max_samples and len(self.df) > max_samples:       # random patient-split-preserving subset (fast mode)
            self.df = self.df.sample(max_samples, random_state=cfg.seed).reset_index(drop=True)
        self.tok, self.cfg = tokenizer, cfg
        self.train = split == "train"
        self._report_cache: Dict[str, Tuple[str, str]] = {}

    def __len__(self):
        return len(self.df)

    def _report(self, path: str) -> Tuple[str, str]:
        if path not in self._report_cache:
            with open(path, encoding="utf-8", errors="ignore") as f:
                self._report_cache[path] = parse_report(f.read())
        return self._report_cache[path]

    def __getitem__(self, i):
        r = self.df.iloc[i]
        image = preprocess_image(Image.open(r.image_path), self.cfg, self.train)
        findings, impression = self._report(r.report_path)
        text = tokenize_report(self.tok, findings, impression, self.cfg.max_text_len)
        y, m = encode_labels(r)
        return {"image": image, **text,
                "labels": torch.from_numpy(y), "label_mask": torch.from_numpy(m),
                "study_id": int(r.study_id)}


# --------------------------------------------------------------------------------------
# Synthetic data — used only for smoke tests when MIMIC-CXR is not available
# --------------------------------------------------------------------------------------
class SyntheticPairs(Dataset):
    """Random images + template reports whose words correlate with labels."""
    WORDS = {
        "Atelectasis": "atelectasis", "Cardiomegaly": "cardiomegaly enlarged heart",
        "Consolidation": "consolidation", "Edema": "edema vascular congestion",
        "Enlarged Cardiomediastinum": "widened mediastinum", "Fracture": "rib fracture",
        "Lung Lesion": "nodule lesion", "Lung Opacity": "opacity", "No Finding": "clear lungs normal",
        "Pleural Effusion": "pleural effusion", "Pleural Other": "pleural thickening",
        "Pneumonia": "pneumonia patchy", "Pneumothorax": "pneumothorax", "Support Devices": "tube line",
    }

    def __init__(self, n: int, tokenizer, cfg: Config, seed: int = 0):
        g = np.random.default_rng(seed)
        self.tok, self.cfg = tokenizer, cfg
        self.raw = g.choice([1.0, 0.0, -1.0, np.nan], size=(n, len(CHEXPERT_LABELS)), p=[.25, .55, .1, .1])
        self.seeds = g.integers(0, 1 << 31, size=n)

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        g = np.random.default_rng(int(self.seeds[i]))
        raw = self.raw[i]
        img = g.normal(0, 1, (1, self.cfg.image_size, self.cfg.image_size)).astype(np.float32)
        S = self.cfg.image_size; step, sz = S // 4, S // 7
        for c, v in enumerate(raw):                    # stamp a class-specific bright patch
            if v == 1.0:
                r0, c0 = (c // 4) * step, (c % 4) * step
                img[0, r0:r0 + sz, c0:c0 + sz] += 2.0
        pos = [self.WORDS[l] for l, v in zip(CHEXPERT_LABELS, raw) if v == 1.0]
        findings = "frontal view of the chest. " + (" and ".join(pos) if pos else "no acute process")
        impression = ("findings consistent with " + ", ".join(pos)) if pos else "no acute cardiopulmonary process"
        text = tokenize_report(self.tok, findings, impression, self.cfg.max_text_len)
        y = np.where(raw == 1.0, 1.0, 0.0).astype(np.float32)
        m = np.where((raw == 1.0) | (raw == 0.0), 1.0, 0.0).astype(np.float32)
        return {"image": torch.from_numpy(img), **text,
                "labels": torch.from_numpy(y), "label_mask": torch.from_numpy(m), "study_id": i}

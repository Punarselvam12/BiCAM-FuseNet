import argparse
from bicam.config import *
from bicam.data import *
from bicam.model import *
from bicam.training import *
from bicam.baselines import BASELINES

parser = argparse.ArgumentParser(description="Train and evaluate BiCAM-FuseNet")
parser.add_argument('--real', action='store_true')
parser.add_argument('--full', action='store_true')
parser.add_argument('--jpg-root', default=Config().mimic_jpg_root)
parser.add_argument('--reports-root', default=Config().mimic_reports_root)
parser.add_argument('--mean', type=float, default=0.0)
parser.add_argument('--std', type=float, default=1.0)
parser.add_argument('--budget', type=float, default=3.5)
parser.add_argument('--samples', type=int, default=0, help='Synthetic training size override')
parser.add_argument('--epochs', type=int, default=0)
parser.add_argument('--output', default='runs/synthetic')
parser.add_argument('--ablation', choices=list(ABLATIONS), default='full')
parser.add_argument('--baseline', choices=list(BASELINES))
parser.add_argument('--all', action='store_true')
parser.add_argument('--all-views', action='store_true')
ARGS = parser.parse_args()
if ARGS.real and ARGS.output == 'runs/synthetic': parser.error('Specify a separate --output for real data')
if ARGS.std <= 0 or (ARGS.samples and ARGS.samples < 8): parser.error('Positive std and at least 8 synthetic samples required')
USE_SYNTHETIC, FAST = not ARGS.real, not ARGS.full
MIMIC_JPG_ROOT, MIMIC_REPORTS_ROOT = ARGS.jpg_root, ARGS.reports_root
IMG_MEAN, IMG_STD, TIME_BUDGET_MIN = ARGS.mean, ARGS.std, ARGS.budget
import os, time, json
from dataclasses import replace
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

def make_cfg(ablation="full", out=None):
    cfg = Config(mimic_jpg_root=MIMIC_JPG_ROOT, mimic_reports_root=MIMIC_REPORTS_ROOT,
                 img_mean=IMG_MEAN, img_std=IMG_STD, num_workers=2)
    if ARGS.all_views: cfg = replace(cfg, views=[])
    if FAST:
        cfg = replace(cfg, **{**FAST_PRESET, "time_budget_min": TIME_BUDGET_MIN})
    cfg = replace(cfg, **ABLATIONS[ablation], output_dir=out or f"{ARGS.output}/{ablation}")
    if USE_SYNTHETIC:
        cfg = replace(cfg, num_workers=0)
    if ARGS.epochs: cfg = replace(cfg, epochs=ARGS.epochs)
    if ARGS.samples: cfg = replace(cfg, batch_size=min(cfg.batch_size, max(1, ARGS.samples // 4)))
    return cfg

_DF = None
def make_datasets(cfg, tok):
    global _DF
    if USE_SYNTHETIC:
        n = ARGS.samples or (2000 if FAST else 4000)
        return SyntheticPairs(n, tok, cfg, 1), SyntheticPairs(n // 4, tok, cfg, 2), SyntheticPairs(n // 4, tok, cfg, 3)
    if _DF is None:
        _DF = build_index(cfg)
    return (MimicCxrPairs(_DF, "train", tok, cfg, cfg.max_train_samples),
            MimicCxrPairs(_DF, "validate", tok, cfg, cfg.max_eval_samples),
            MimicCxrPairs(_DF, "test", tok, cfg, cfg.max_eval_samples))

def run(ablation="full", baseline=None):
    t0 = time.time()
    cfg = make_cfg(ablation, out=f"{ARGS.output}/{baseline}" if baseline else None)
    set_seed(cfg.seed)
    tok, bert = build_text_backbone(cfg, tiny_offline=USE_SYNTHETIC)
    tr, va, te = make_datasets(cfg, tok)
    print(f"[{baseline or ablation}] train={len(tr)} val={len(va)} test={len(te)}")
    model = (BASELINES[baseline](cfg, bert=bert) if baseline else build_model(cfg, bert)).to(device)
    train(model, cfg, tr, va, device)
    model.load_state_dict(torch.load(os.path.join(cfg.output_dir, "best.pt"), map_location=device)["model"])
    rep = evaluate(model, cfg, te, device)
    s = {k: round(v, 4) for k, v in rep["all_14"].items() if k != "per_class"}
    print("TEST (14 labels):", json.dumps(s))
    print(f"wall time: {(time.time() - t0) / 60:.2f} min")
    return model, tok, te, cfg, rep


if __name__ == '__main__':
    if ARGS.all:
        for a in ABLATIONS: run(a)
        for b in BASELINES: run(baseline=b)
    else: run(ARGS.ablation, ARGS.baseline)


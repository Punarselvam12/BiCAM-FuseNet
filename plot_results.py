import argparse, json, os
import numpy as np
import pandas as pd
from bicam.figures import *
from bicam.interpretability import modality_contribution
p=argparse.ArgumentParser(); p.add_argument('--runs', default='runs/synthetic'); p.add_argument('--output', default='figures'); a=p.parse_args()
R = {n: json.load(open(f"{a.runs}/{n}/test_metrics.json")) for n in sorted(os.listdir(a.runs))
     if os.path.exists(f"{a.runs}/{n}/test_metrics.json")}
OUT = a.output; os.makedirs(OUT, exist_ok=True)
keys = ["auc_macro", "auc_micro", "f1_macro", "f1_micro", "accuracy", "sensitivity_macro", "specificity_macro"]
print(pd.DataFrame({n: {k: r["all_14"][k] for k in keys} for n, r in R.items()}).T.round(3))

base_names = [k for k in ("convirt", "medvill", "biovil", "mehr_attn") if k in R]
comp = {k: R[k] for k in base_names + ["full"]}
metric_bars(comp, f"{OUT}/fig5_performance.png")
per_class_auc(comp, f"{OUT}/fig6_per_class_auc.png")
abl = {k: v for k, v in R.items() if k not in base_names}
if len(abl) > 1:
    metric_bars(abl, f"{OUT}/fig7_ablation.png"); relative_drop(abl, "full", f"{OUT}/fig8_relative_drop.png")
    heatmap(abl, f"{OUT}/fig9a_heatmap.png")
if all(k in R for k in ("image_only", "text_only")):
    per_class_auc({k: R[k] for k in ("image_only", "text_only", "full")}, f"{OUT}/fig12_unimodal_auc.png")
    unimodal_gain(R, "full", "image_only", "text_only", OUT)

mc = modality_contribution(dict(np.load(f"{a.runs}/full/test_predictions.npz")))
print(pd.DataFrame(mc).T.round(3))
modality_contribution_plot(mc, OUT)
training_curves(json.load(open(f"{a.runs}/full/history.json")), f"{OUT}/fig15_training_curves.png")

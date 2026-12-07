from .config import Config
from .data import SyntheticPairs
from .model import masked_bce, count_parameters
from .metrics import full_report, masked_accuracy
"""Training / evaluation loops (Section 4.3)."""
import json
import os
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_text_backbone(cfg: Config, tiny_offline: bool = False):
    """Returns (tokenizer, bert). `tiny_offline` builds a small random BERT + toy vocab for smoke tests."""
    if not tiny_offline:
        from transformers import AutoTokenizer, AutoModel
        return AutoTokenizer.from_pretrained(cfg.text_model_name), AutoModel.from_pretrained(cfg.text_model_name)
    import tempfile
    from transformers import BertConfig, BertModel, BertTokenizerFast
    words = sorted({w for s in SyntheticPairs.WORDS.values() for w in s.split()} |
                   set("frontal view of the chest and no acute process findings consistent with cardiopulmonary , .".split()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "vocab.txt"), "w") as f:
        f.write("\n".join(vocab))
    tok = BertTokenizerFast(os.path.join(d, "vocab.txt"), do_lower_case=True)
    bert = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=cfg.d_model, num_hidden_layers=2,
                                num_attention_heads=cfg.n_heads, intermediate_size=cfg.d_ff,
                                max_position_embeddings=max(512, cfg.max_text_len)))
    return tok, bert


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device, amp=True, need_weights=False) -> Dict[str, np.ndarray]:
    model.eval()
    P, Y, Mk, G, ITT, TTI, IDS, losses = [], [], [], [], [], [], [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        batch = to_device(batch, device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            out = model(batch, need_weights=need_weights)
        loss = masked_bce(out["logits"], batch["labels"], batch["label_mask"])
        if loss is not None:
            losses.append((loss.item(), batch["label_mask"].sum().item()))
        P.append(torch.sigmoid(out["logits"].float()).cpu()); Y.append(batch["labels"].cpu()); Mk.append(batch["label_mask"].cpu())
        IDS.append(batch["study_id"].cpu() if torch.is_tensor(batch["study_id"]) else torch.tensor(batch["study_id"]))
        if out.get("gate") is not None: G.append(out["gate"].float().cpu())
        if need_weights:
            if out.get("itt_mag") is not None: ITT.append(out["itt_mag"].float().cpu())
            if out.get("tti_mag") is not None: TTI.append(out["tti_mag"].float().cpu())
    res = {"probs": torch.cat(P).numpy(), "labels": torch.cat(Y).numpy(), "mask": torch.cat(Mk).numpy(),
           "study_id": torch.cat(IDS).numpy()}
    res["loss"] = sum(l * n for l, n in losses) / max(1, sum(n for _, n in losses))
    if G: res["gate"] = torch.cat(G).numpy()
    if ITT: res["itt_mag"] = torch.cat(ITT).numpy()
    if TTI: res["tti_mag"] = torch.cat(TTI).numpy()
    return res


def train(model, cfg: Config, train_ds, val_ds, device, log_every: int = 50) -> Dict:
    from transformers import get_linear_schedule_with_warmup
    os.makedirs(cfg.output_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.output_dir, "config.json"))
    pin = device.type == "cuda"
    tl = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin, drop_last=True)
    vl = DataLoader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]; no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    total = cfg.epochs * len(tl)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tot, trn = count_parameters(model)
    print(f"params: total={tot/1e6:.1f}M trainable={trn/1e6:.1f}M | steps/epoch={len(tl)}")
    history, best, bad = [], float("inf"), 0
    t_start, budget = time.time(), cfg.time_budget_min * 60
    out_of_time = False
    for epoch in range(1, cfg.epochs + 1):
        model.train(); t0 = time.time()
        run_loss = run_n = 0.0; P, Y, Mk = [], [], []
        for step, batch in enumerate(tqdm(tl, desc=f"epoch {epoch}", leave=False)):
            if budget and time.time() - t_start > budget:
                out_of_time = True; break
            batch = to_device(batch, device)
            with torch.autocast(device.type, enabled=use_amp):
                out = model(batch)
            loss = masked_bce(out["logits"], batch["labels"], batch["label_mask"])
            if loss is None:                                   # no valid annotation in batch
                continue
            if "aux_loss" in out:                              # baselines with contrastive objectives
                loss = loss + out["aux_loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            n = batch["label_mask"].sum().item(); run_loss += loss.item() * n; run_n += n
            P.append(torch.sigmoid(out["logits"].detach().float()).cpu()); Y.append(batch["labels"].cpu()); Mk.append(batch["label_mask"].cpu())
            if log_every and step % log_every == 0:
                tqdm.write(f"  step {step}/{len(tl)} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
        tr_acc = masked_accuracy(torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(Mk).numpy(), cfg.threshold) if P else float("nan")
        val = predict(model, vl, device, cfg.amp)
        va_rep = full_report(val["probs"], val["labels"], val["mask"], cfg.threshold)["all_14"]
        rec = {"epoch": epoch, "train_loss": run_loss / max(1, run_n), "train_acc": tr_acc,
               "val_loss": val["loss"], "val_acc": va_rep["accuracy"], "val_auc_macro": va_rep["auc_macro"],
               "val_f1_macro": va_rep["f1_macro"], "time_s": time.time() - t0}
        history.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
        with open(os.path.join(cfg.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        if val["loss"] < best:                                 # early stopping on validation loss
            best, bad = val["loss"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(cfg.output_dir, "best.pt"))
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stopping at epoch {epoch}"); break
        if out_of_time:
            print(f"time budget {cfg.time_budget_min} min reached during epoch {epoch}"); break
    return {"history": history, "best_val_loss": best}


def evaluate(model, cfg: Config, test_ds, device, save_prefix: Optional[str] = "test") -> Dict:
    loader = DataLoader(test_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    res = predict(model, loader, device, cfg.amp, need_weights=True)
    report = full_report(res["probs"], res["labels"], res["mask"], cfg.threshold)
    if save_prefix:
        np.savez_compressed(os.path.join(cfg.output_dir, f"{save_prefix}_predictions.npz"),
                            **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
        with open(os.path.join(cfg.output_dir, f"{save_prefix}_metrics.json"), "w") as f:
            json.dump(report, f, indent=2)
    return report

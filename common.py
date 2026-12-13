"""Shared constants, helpers, prediction loop and metrics for the EMOTIC project."""
import json
import os
import random

import numpy as np
import torch

# ----------------------------------------------------------------------------------
# Constants (must match the preprocessing already done in the notebook)
# ----------------------------------------------------------------------------------
DEFAULT_DATASET_PATH = "/kaggle/input/emotic-dataset"
CACHE_ROOT = os.environ.get("EMOTIC_CACHE_DIR", DEFAULT_DATASET_PATH) # [KAGGLE CHANGE]
RUNS_ROOT = os.environ.get("EMOTIC_RUNS_DIR", os.path.join(DEFAULT_DATASET_PATH,"emotic_runs")) # [KAGGLE CHANGE]
CACHE_ROOT = os.environ.get("EMOTIC_CACHE_DIR", DEFAULT_DATASET_PATH)
RUNS_ROOT = os.environ.get("EMOTIC_RUNS_DIR", os.path.join(DEFAULT_DATASET_PATH, "emotic_runs"))
CACHE_NAME = "person_dataset_v2.pkl"                      # written by notebook CELL 17
FEATURE_SUBDIR = os.path.join("landmark_features_v2", "features")  # CELL 43
IMAGE_SIZE = 224
CROP_PAD = 0.10            # same +10 % padding used by crop_person() during landmark extraction
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_EMOTIONS = 26
LM_DIM = 136               # 68 points x 2, centred and divided by face size
VAD_MIN, VAD_MAX = 1.0, 10.0   # EMOTIC VAD annotations are on a 1-10 scale
VAD_NAMES = ["valence", "arousal", "dominance"]

# Ablation grid (roadmap Phase 5.3)
ABLATIONS = {
    "A_person_only":        dict(use_context=False, use_landmarks=False, use_attention=False),
    "B_person_context":     dict(use_context=True,  use_landmarks=False, use_attention=False),
    "C_person_ctx_lm":      dict(use_context=True,  use_landmarks=True,  use_attention=False),
    "D_full_with_attention": dict(use_context=True,  use_landmarks=True,  use_attention=True),
    # Extra row that isolates attention's effect on the person branch only (optional)
    "E_no_landmarks_attn":  dict(use_context=True,  use_landmarks=False, use_attention=True),
}
MAIN_ABLATIONS = ["A_person_only", "B_person_context", "C_person_ctx_lm", "D_full_with_attention"]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def vad_to_unit(v):
    return (v - VAD_MIN) / (VAD_MAX - VAD_MIN)


def unit_to_vad(u):
    return u * (VAD_MAX - VAD_MIN) + VAD_MIN


def atomic_torch_save(obj, path):
    """Write to a temp file, then rename, so an interrupted save never corrupts the checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def model_inputs(batch):
    return dict(person=batch["person"], context=batch["context"], lm=batch["lm"], face=batch["face"])


# ----------------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------------
def masked_mse(pred, target, mask):
    """Masked MSE: missing VAD values (mask = 0) cannot contribute to loss or gradients."""
    mask = mask.float()
    se = ((pred - torch.nan_to_num(target)) ** 2) * mask
    return se.sum() / mask.sum().clamp(min=1.0)


# ----------------------------------------------------------------------------------
# Prediction + metrics
# ----------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device, use_amp=False):
    """Returns dict with probs (N,26), vad (N,3; original 1-10 scale), targets, vad_target, vad_mask."""
    model.eval()
    P, V, Y, VT, VM = [], [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            out = model(**model_inputs(batch))
        P.append(torch.sigmoid(out["emotion_logits"].float()).cpu())
        V.append(out["vad"].float().cpu())
        Y.append(batch["emotion"].cpu())
        VT.append(batch["vad"].cpu())
        VM.append(batch["vad_mask"].cpu())
    cat = lambda xs: torch.cat(xs).numpy()
    return dict(probs=cat(P), vad=unit_to_vad(cat(V)), targets=cat(Y),
                vad_target=unit_to_vad(cat(VT)), vad_mask=cat(VM).astype(bool))


def tune_thresholds(probs, targets, grid=None):
    """Per-class threshold maximising F1 -- call ONLY with validation data."""
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else grid
    thr = np.full(targets.shape[1], 0.5, dtype=np.float32)
    for c in range(targets.shape[1]):
        y = targets[:, c] > 0.5
        if y.sum() == 0:
            continue
        best_f, best_t = -1.0, 0.5
        for t in grid:
            p = probs[:, c] >= t
            tp = (p & y).sum()
            f = 2 * tp / max(1, p.sum() + y.sum())
            if f > best_f:
                best_f, best_t = f, t
        thr[c] = best_t
    return thr


def emotion_metrics(probs, targets, thresholds=None, class_names=None):
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, jaccard_score
    targets = (targets > 0.5).astype(int)
    C = targets.shape[1]
    valid = targets.sum(0) > 0
    ap = np.full(C, np.nan)
    for c in np.where(valid)[0]:
        ap[c] = average_precision_score(targets[:, c], probs[:, c])
    thr = np.full(C, 0.5) if thresholds is None else np.asarray(thresholds)
    pred = (probs >= thr).astype(int)
    p, r, f, sup = precision_recall_fscore_support(targets, pred, average=None, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(targets, pred, average="micro", zero_division=0)
    names = class_names or [f"class_{i}" for i in range(C)]
    per_class = [dict(emotion=names[c], support=int(targets[:, c].sum()), precision=float(p[c]),
                      recall=float(r[c]), f1=float(f[c]),
                      ap=None if np.isnan(ap[c]) else float(ap[c]), threshold=float(thr[c]))
                 for c in range(C)]
    return dict(per_label_accuracy=float((pred == targets).mean()),
                all_zeros_accuracy=float((targets == 0).mean()),
                jaccard=float(jaccard_score(targets, pred, average="samples", zero_division=0)),
                mAP=float(np.nanmean(ap)) if valid.any() else 0.0,
                macro_f1=float(f[valid].mean()) if valid.any() else 0.0,
                micro_f1=float(mf), micro_precision=float(mp), micro_recall=float(mr),
                per_class=per_class)


def vad_metrics(pred, target, mask):
    """MSE / MAE / Pearson on valid ground-truth values only (original 1-10 scale)."""
    out = {}
    for d, name in enumerate(VAD_NAMES):
        m = mask[:, d]
        n = int(m.sum())
        if n == 0:
            out[name] = dict(n=0, mse=None, mae=None, pearson=None)
            continue
        e = pred[m, d] - target[m, d]
        pear = None
        if n > 2 and pred[m, d].std() > 1e-8 and target[m, d].std() > 1e-8:
            pear = float(np.corrcoef(pred[m, d], target[m, d])[0, 1])
        out[name] = dict(n=n, mse=float((e ** 2).mean()), mae=float(np.abs(e).mean()), pearson=pear)
    valid = [v for v in out.values() if v["mse"] is not None]
    out["mean"] = dict(mse=float(np.mean([v["mse"] for v in valid])) if valid else None,
                       mae=float(np.mean([v["mae"] for v in valid])) if valid else None)
    return out

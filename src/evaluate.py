"""Evaluate the best checkpoint: thresholds tuned on VAL only, metrics reported on TEST.

  python evaluate.py --name D_full_with_attention --export_dir /kaggle/input/emotic-dataset/deploy
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, VAD_MAX, VAD_MIN, atomic_torch_save,
                    atomic_write_json, emotion_metrics, predict, tune_thresholds, vad_metrics)
from dataset import EmoticDataset
from model import build_model
from train import get_parser, make_loader, resolve


def evaluate(args):
    args = resolve(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    best_p = os.path.join(args.out_dir, "best.pth")
    ck = torch.load(best_p, map_location=device, weights_only=False)
    ck["model_config"].pop("use_adaptive_fusion", None)
    ck["model_config"].pop("mask_context_person", None)
    cfg = ck["model_config"]
    model = build_model(**cfg, pretrained=False).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    val_ds = EmoticDataset("val", args.dataset_path, cfg["use_context"], False, args.limit_eval, image_root=args.image_root)
    test_ds = EmoticDataset("test", args.dataset_path, cfg["use_context"], False, args.limit_eval, image_root=args.image_root)
    classes = test_ds.classes
    bs = args.batch_size * 2

    pv = predict(model, make_loader(val_ds, bs, args), device, use_amp)
    thr = tune_thresholds(pv["probs"], pv["targets"])                 # VAL only, then frozen
    pt = predict(model, make_loader(test_ds, bs, args), device, use_amp)

    em_tuned = emotion_metrics(pt["probs"], pt["targets"], thr, classes)
    em_05 = emotion_metrics(pt["probs"], pt["targets"], None, classes)
    vm = vad_metrics(pt["vad"], pt["vad_target"], pt["vad_mask"])

    # Face / no-face breakdown (error analysis): does the model cope when landmarks are missing?
    face = test_ds.face[test_ds.indices] > 0.5
    breakdown = {}
    for name, m in [("face_detected", face), ("no_face", ~face)]:
        if m.sum() > 10:
            e = emotion_metrics(pt["probs"][m], pt["targets"][m], thr, classes)
            v = vad_metrics(pt["vad"][m], pt["vad_target"][m], pt["vad_mask"][m])
            breakdown[name] = dict(n=int(m.sum()), mAP=e["mAP"], macro_f1=e["macro_f1"],
                                   micro_f1=e["micro_f1"], vad_mae=v["mean"]["mae"])

    res = dict(name=args.name, model_config=cfg, best_epoch=ck["epoch"], val_mAP=ck["val_mAP"],
               test=dict(mAP=em_tuned["mAP"], macro_f1=em_tuned["macro_f1"], micro_f1=em_tuned["micro_f1"],
                         micro_precision=em_tuned["micro_precision"], micro_recall=em_tuned["micro_recall"],
                         macro_f1_threshold_0_5=em_05["macro_f1"], micro_f1_threshold_0_5=em_05["micro_f1"],
                         vad=vm, n_test=len(test_ds)),
               face_breakdown=breakdown)
    os.makedirs(args.out_dir, exist_ok=True)
    atomic_write_json(res, os.path.join(args.out_dir, "metrics.json"))
    atomic_write_json(dict(classes=classes, thresholds=thr), os.path.join(args.out_dir, "thresholds.json"))
    pd.DataFrame(em_tuned["per_class"]).to_csv(os.path.join(args.out_dir, "per_class_metrics.csv"), index=False)
    np.savez_compressed(os.path.join(args.out_dir, "test_predictions.npz"), probs=pt["probs"], vad=pt["vad"],
                        targets=pt["targets"], vad_target=pt["vad_target"], vad_mask=pt["vad_mask"],
                        index=test_ds.indices, face=face)

    print(f"\n[{args.name}] TEST  mAP {res['test']['mAP']:.4f} | macro-F1 {res['test']['macro_f1']:.4f} | "
          f"micro-F1 {res['test']['micro_f1']:.4f} | VAD MAE {vm['mean']['mae']:.3f} | VAD MSE {vm['mean']['mse']:.3f}")
    for k in ["valence", "arousal", "dominance"]:
        print(f"   {k:9s} MSE {vm[k]['mse']:.3f}  MAE {vm[k]['mae']:.3f}  r {vm[k]['pearson']}")

    if getattr(args, "export_dir", None):
        export_bundle(args.export_dir, ck, cfg, classes, thr)
    return res


def export_bundle(export_dir, ck, cfg, classes, thr):
    """Single file the Streamlit app needs: weights + architecture + class order + thresholds + preprocessing."""
    os.makedirs(export_dir, exist_ok=True)
    bundle = dict(model=ck["model"], model_config=cfg, classes=list(classes), thresholds=np.asarray(thr).tolist(),
                  image_size=IMAGE_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD, vad_range=[VAD_MIN, VAD_MAX],
                  landmark_preprocessing="face_alignment 2D-68; person box +10% pad; 512px letterbox; "
                                         "centre on face mean, divide by max(ptp_x, ptp_y); missing face -> zeros + flag 0")
    path = os.path.join(export_dir, "model_bundle.pth")
    atomic_torch_save(bundle, path)
    print("Exported deployment bundle ->", path)


if __name__ == "__main__":
    p = get_parser()
    p.add_argument("--export_dir", default=None)
    evaluate(p.parse_args())

"""Resumable training for the EMOTIC multimodal model.

  python train.py --name D_full_with_attention                   # full model
  python train.py --name A_person_only --no_context --no_landmarks --no_attention
  python train.py --name D_full_with_attention --batch_size 8    # smaller batch if memory is tight

Re-run the SAME command after a crash/disconnect: it resumes from latest.pth (even mid-epoch).
Early stopping + best-model selection use validation mAP.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ABLATIONS, DEFAULT_DATASET_PATH, atomic_torch_save, atomic_write_json,
                    emotion_metrics, masked_mse, model_inputs, predict, seed_everything, to_device,
                    vad_metrics)
from dataset import EmoticDataset
from model import build_model


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="D_full_with_attention")
    p.add_argument("--dataset_path", default=DEFAULT_DATASET_PATH)
    p.add_argument("--image_root", default=None, help="optional local copy of the image folders (faster than Kaggle input)")
    p.add_argument("--out_dir", default=None, help="default: <dataset_path>/emotic_runs/<name>")
    p.add_argument("--no_context", action="store_true")
    p.add_argument("--no_landmarks", action="store_true")
    p.add_argument("--no_attention", action="store_true")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_vad", type=float, default=3.0, help="weight of the VAD loss (tune on validation)")
    p.add_argument("--patience", type=int, default=4, help="early-stopping patience (epochs)")
    p.add_argument("--ckpt_every", type=int, default=300, help="save latest.pth every N steps")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--limit_train", type=int, default=None, help="use a subset (smoke tests)")
    p.add_argument("--limit_eval", type=int, default=None)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_pos_weight", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def resolve(args):
    args.out_dir = args.out_dir or os.path.join(os.environ.get("EMOTIC_RUNS_DIR", os.path.join(args.dataset_path, "emotic_runs")), args.name)
    return args


def model_kwargs(args):
    return dict(use_context=not args.no_context, use_landmarks=not args.no_landmarks,
                use_attention=not args.no_attention, backbone=args.backbone,
                pretrained=not args.no_pretrained)


def make_loader(ds, batch_size, args, shuffle=False, sampler=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle if sampler is None else False,
                      sampler=sampler, num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False, drop_last=False)


def train(args):
    args = resolve(args)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and not args.no_amp
    os.makedirs(args.out_dir, exist_ok=True)
    latest_p, best_p = os.path.join(args.out_dir, "latest.pth"), os.path.join(args.out_dir, "best.pth")
    done_p = os.path.join(args.out_dir, "done.json")
    if os.path.isfile(done_p):
        print(f"[{args.name}] already finished -> skipping training ({done_p})")
        return

    mk = model_kwargs(args)
    train_ds = EmoticDataset("train", args.dataset_path, mk["use_context"], True, args.limit_train, image_root=args.image_root)
    val_ds = EmoticDataset("val", args.dataset_path, mk["use_context"], False, args.limit_eval, image_root=args.image_root)
    print(f"[{args.name}] train people {len(train_ds):,} | val people {len(val_ds):,} | device {device} | amp {use_amp}")
    print("  config:", mk)

    model = build_model(**{k: v for k, v in mk.items()}).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.lr_backbone, args.lr_head), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_w = None if args.no_pos_weight else train_ds.pos_weight().to(device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    state = dict(epoch=0, step=0, best=-1.0, bad=0, history=[], loss_sum=0.0, loss_n=0)
    if os.path.isfile(latest_p):
        ck = torch.load(latest_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"  RESUMED from epoch {state['epoch'] + 1}, step {state['step']} (best val mAP {state['best']:.4f})")

    def save_latest():
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                               scaler=scaler.state_dict(), state=state, args=vars(args)), latest_p)

    atomic_write_json(vars(args), os.path.join(args.out_dir, "config.json"))
    n = len(train_ds)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size

    for epoch in range(state["epoch"], args.epochs):
        model.train()
        g = torch.Generator().manual_seed(args.seed + epoch)       # deterministic order -> exact mid-epoch resume
        perm = torch.randperm(n, generator=g).tolist()
        start = state["step"]
        loader = make_loader(train_ds, args.batch_size, args, sampler=perm[start * args.batch_size:])
        t0 = time.time()
        for batch in loader:
            batch = to_device(batch, device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(**model_inputs(batch))
            l_emo = bce(out["emotion_logits"].float(), batch["emotion"])
            l_vad = masked_mse(out["vad"].float(), batch["vad"], batch["vad_mask"])
            loss = l_emo + args.lambda_vad * l_vad
            if not torch.isfinite(loss):
                print("  non-finite loss, skipping batch"); opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

            state["step"] += 1; state["loss_sum"] += float(loss); state["loss_n"] += 1
            if state["step"] % 50 == 0:
                print(f"  ep {epoch + 1}/{args.epochs} step {state['step']}/{steps_per_epoch} "
                      f"loss {state['loss_sum'] / state['loss_n']:.4f} (emo {float(l_emo):.3f} vad {float(l_vad):.4f}) "
                      f"{(time.time() - t0):.0f}s", flush=True)
            if state["step"] % args.ckpt_every == 0:
                save_latest()
        train_loss = state["loss_sum"] / max(1, state["loss_n"])

        # ---- validation ----
        pred = predict(model, make_loader(val_ds, args.batch_size * 2, args), device, use_amp)
        em = emotion_metrics(pred["probs"], pred["targets"], None, val_ds.classes)
        vm = vad_metrics(pred["vad"], pred["vad_target"], pred["vad_mask"])
        score = em["mAP"]
        improved = score > state["best"]
        if improved:
            state["best"], state["bad"] = score, 0
            atomic_torch_save(dict(model=model.state_dict(), model_config=model.config(), epoch=epoch + 1,
                                   val_mAP=score, classes=train_ds.classes), best_p)
        else:
            state["bad"] += 1
        row = dict(epoch=epoch + 1, train_loss=round(train_loss, 5), val_mAP=round(score, 5),
                   val_macro_f1_t05=round(em["macro_f1"], 5), val_vad_mae=round(vm["mean"]["mae"] or 0, 5),
                   val_vad_mse=round(vm["mean"]["mse"] or 0, 5), best=improved, seconds=round(time.time() - t0))
        state["history"].append(row)
        print("  ->", row, flush=True)

        state.update(epoch=epoch + 1, step=0, loss_sum=0.0, loss_n=0)
        sched.step()
        save_latest()
        with open(os.path.join(args.out_dir, "training_history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(state["history"][0].keys())); w.writeheader(); w.writerows(state["history"])
        if state["bad"] >= args.patience:
            print(f"  early stopping (no val mAP improvement for {args.patience} epochs)"); break

    atomic_write_json(dict(best_val_mAP=state["best"], epochs_run=state["epoch"]), done_p)
    print(f"[{args.name}] training finished. Best val mAP {state['best']:.4f} -> {best_p}")


if __name__ == "__main__":
    train(get_parser().parse_args())

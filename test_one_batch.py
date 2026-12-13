"""Phase-3 sanity test: shapes, forward, loss, backward for every ablation config on ONE real batch.
  python test_one_batch.py --dataset_path /kaggle/input/emotic-dataset --batch_size 4
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ABLATIONS, masked_mse, model_inputs, to_device
from dataset import EmoticDataset
from model import build_model
from train import get_parser, make_loader


def main():
    args = get_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = EmoticDataset("train", args.dataset_path, True, True, args.limit_train or 64, image_root=args.image_root)
    batch = next(iter(make_loader(ds, args.batch_size, args, shuffle=True)))
    print("BATCH SHAPES")
    for k, v in batch.items():
        print(f"  {k:9s} {tuple(v.shape)} {v.dtype}  min {v.float().min():.3f} max {v.float().max():.3f}")
    batch = to_device(batch, device)
    bce = torch.nn.BCEWithLogitsLoss()
    for name, cfg in ABLATIONS.items():
        m = build_model(**cfg, pretrained=not args.no_pretrained).to(device).train()
        out = m(**model_inputs(batch), return_attn=True)
        assert out["emotion_logits"].shape == (batch["person"].shape[0], 26)
        assert out["vad"].shape == (batch["person"].shape[0], 3)
        assert (out["person_attention"] is not None) == cfg["use_attention"]
        loss = bce(out["emotion_logits"], batch["emotion"]) + masked_mse(out["vad"], batch["vad"], batch["vad_mask"])
        loss.backward()
        no_grad = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert torch.isfinite(loss) and not no_grad, f"{name}: loss {loss} / params without grad: {no_grad[:3]}"
        params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"OK  {name:24s} params {params:5.1f}M  loss {loss.item():.4f}")
    print("\nAll configurations passed forward + loss + backward.")


if __name__ == "__main__":
    main()

"""Run the ablation grid (train + evaluate each config in its own process) and build the results table.

  python ablation.py --epochs 12                 # A, B, C, D (full)
  python ablation.py --include_extra             # also E (attention without landmarks)
Finished runs are skipped, so the script is safe to re-run after a disconnect.
"""
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ABLATIONS, MAIN_ABLATIONS
from train import get_parser, resolve


def flags(cfg):
    f = []
    if not cfg["use_context"]: f.append("--no_context")
    if not cfg["use_landmarks"]: f.append("--no_landmarks")
    if not cfg["use_attention"]: f.append("--no_attention")
    return f


def main():
    p = get_parser()
    p.add_argument("--include_extra", action="store_true")
    p.add_argument("--export_dir", default=None, help="export bundle of the FULL model here")
    args, extra = p.parse_known_args()
    names = MAIN_ABLATIONS + (["E_no_landmarks_attn"] if args.include_extra else [])
    passthru = [a for a in sys.argv[1:] if a not in ("--include_extra",)]
    # remove --name/--export_dir from passthrough, they are set per run
    clean, skip = [], False
    for i, a in enumerate(passthru):
        if skip: skip = False; continue
        if a in ("--name", "--export_dir", "--out_dir"): skip = True; continue
        clean.append(a)
    base = resolve(args)
    root = os.environ.get("EMOTIC_RUNS_DIR", os.path.join(args.dataset_path, "emotic_runs"))
    rows = []
    for name in names:
        cfg = ABLATIONS[name]
        out_dir = os.path.join(root, name)
        mpath = os.path.join(out_dir, "metrics.json")
        if not os.path.isfile(mpath):
            cmd = [sys.executable, os.path.join(HERE, "train.py"), "--name", name, "--out_dir", out_dir] + flags(cfg) + clean
            print("\n>>>", " ".join(cmd)); subprocess.run(cmd, check=True)
            ecmd = [sys.executable, os.path.join(HERE, "evaluate.py"), "--name", name, "--out_dir", out_dir] + clean
            if name == "D_full_with_attention" and args.export_dir:
                ecmd += ["--export_dir", args.export_dir]
            print("\n>>>", " ".join(ecmd)); subprocess.run(ecmd, check=True)
        with open(mpath) as f:
            m = json.load(f)
        t = m["test"]
        rows.append({"Experiment": name, "Person": "Yes", "Context": "Yes" if cfg["use_context"] else "No",
                     "Landmarks": "Yes" if cfg["use_landmarks"] else "No",
                     "Attention": "Yes" if cfg["use_attention"] else "No",
                     "mAP": t["mAP"], "Macro-F1": t["macro_f1"], "Micro-F1": t["micro_f1"],
                     "VAD MAE": t["vad"]["mean"]["mae"], "VAD MSE": t["vad"]["mean"]["mse"],
                     "Valence MAE": t["vad"]["valence"]["mae"], "Arousal MAE": t["vad"]["arousal"]["mae"],
                     "Dominance MAE": t["vad"]["dominance"]["mae"], "Best epoch": m["best_epoch"]})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(root, "_summary"), exist_ok=True)
    df.to_csv(os.path.join(root, "_summary", "ablation_results.csv"), index=False)
    with open(os.path.join(root, "_summary", "ablation_results.md"), "w") as f:
        f.write(df.round(4).to_markdown(index=False))
    print("\n", df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

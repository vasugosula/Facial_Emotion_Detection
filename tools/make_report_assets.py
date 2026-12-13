"""Builds report figures/tables from REAL results (nothing is invented):
  architecture diagram, training curves, per-class AP chart, ablation chart + markdown tables.
  python tools/make_report_assets.py --runs /kaggle/input/emotic-dataset/emotic_runs --out report_assets
"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", default="report_assets")
ap.add_argument("--full", default="D_full_with_attention"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- architecture diagram ----
fig, ax = plt.subplots(figsize=(12, 5)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 5)
def box(x, y, w, h, t, c="#dbe7f5"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#33507a")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->"))
rows = [(3.6, "Person crop\n224x224", "ResNet-18\n(person)", "CBAM\nchannel+spatial"),
        (2.0, "Full scene\n224x224", "ResNet-18\n(context)", "CBAM\nchannel+spatial"),
        (0.4, "68 landmarks\n136-d + face flag", "Landmark MLP\n137-256-128", None)]
for y, a1, a2, a3 in rows:
    box(0.1, y, 1.9, 1, a1, "#f1e3c8"); arrow(2.0, y + .5, 2.6, y + .5); box(2.6, y, 1.9, 1, a2)
    if a3: arrow(4.5, y + .5, 5.1, y + .5); box(5.1, y, 1.9, 1, a3, "#f6d4d4"); arrow(7.0, y + .5, 7.6, 2.5)
    else: arrow(4.5, y + .5, 7.6, 2.5)
box(7.6, 2.0, 1.6, 1, "Concatenate +\nFusion MLP 512", "#d8ecd5"); arrow(9.2, 2.5, 9.8, 3.4); arrow(9.2, 2.5, 9.8, 1.6)
box(9.8, 3.0, 2.0, 0.9, "Emotion head\n26 logits (sigmoid)", "#e8d9f1"); box(9.8, 1.2, 2.0, 0.9, "VAD head\n3 values", "#e8d9f1")
fig.savefig(os.path.join(a.out, "architecture.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- training curves ----
h = os.path.join(a.runs, a.full, "training_history.csv")
if os.path.isfile(h):
    d = pd.read_csv(h); fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(d.epoch, d.train_loss, marker="o"); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(d.epoch, d.val_mAP, marker="o", color="C1"); ax[1].set_title("Validation mAP"); ax[1].set_xlabel("epoch")
    fig.savefig(os.path.join(a.out, "training_curves.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- per-class AP ----
pc = os.path.join(a.runs, a.full, "per_class_metrics.csv")
if os.path.isfile(pc):
    d = pd.read_csv(pc).dropna(subset=["ap"]).sort_values("ap")
    fig, ax = plt.subplots(figsize=(6, 7)); ax.barh(d.emotion, d.ap); ax.set_xlabel("average precision (test)")
    fig.savefig(os.path.join(a.out, "per_class_ap.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    d.sort_values("ap", ascending=False).round(3).to_markdown(os.path.join(a.out, "per_class_table.md"), index=False)

# ---- ablation ----
ab = os.path.join(a.runs, "_summary", "ablation_results.csv")
if os.path.isfile(ab):
    d = pd.read_csv(ab); fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    d.plot.bar(x="Experiment", y=["mAP", "Macro-F1", "Micro-F1"], ax=ax[0], rot=25); ax[0].set_title("Emotion metrics (test)")
    d.plot.bar(x="Experiment", y=["VAD MAE"], ax=ax[1], rot=25, color="C3"); ax[1].set_title("VAD MAE (test, lower is better)")
    fig.savefig(os.path.join(a.out, "ablation.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    d.round(4).to_markdown(os.path.join(a.out, "ablation_table.md"), index=False)

# ---- face / no-face breakdown ----
mj = os.path.join(a.runs, a.full, "metrics.json")
if os.path.isfile(mj):
    m = json.load(open(mj)); rows = [dict(subset=k, **v) for k, v in m["face_breakdown"].items()]
    if rows: pd.DataFrame(rows).round(4).to_markdown(os.path.join(a.out, "face_breakdown_table.md"), index=False)
print("assets written to", a.out)

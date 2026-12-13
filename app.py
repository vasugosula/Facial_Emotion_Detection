"""Streamlit app:  streamlit run app.py -- --bundle /kaggle/input/emotic-dataset/deploy/model_bundle.pth"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from inference import EmoticPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=os.environ.get("EMOTIC_BUNDLE", "deploy/model_bundle.pth"))
ARGS, _ = ap.parse_known_args()

st.set_page_config(page_title="EMOTIC Emotion Recognition", layout="wide")
st.title("Facial emotion recognition with context, landmarks and attention")
st.caption("26 EMOTIC emotion categories (multi-label) + Valence / Arousal / Dominance (1-10).")


@st.cache_resource(show_spinner="Loading model ...")
def load(path):
    return EmoticPredictor(path)


bundle = st.sidebar.text_input("Model bundle", ARGS.bundle)
if not os.path.isfile(bundle):
    st.error(f"Model bundle not found: {bundle}\n\nRun evaluate.py with --export_dir first."); st.stop()
P = load(bundle)
st.sidebar.write("Model:", {k: v for k, v in P.cfg.items() if k.startswith("use_")})
mode = st.sidebar.radio("Which person?", ["Detect people automatically", "Whole image", "Enter box manually"])
thr_mode = st.sidebar.radio("Show emotions", ["Above tuned thresholds", "Top 5 by probability"])

up = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Upload a photo to begin."); st.stop()
try:
    img = Image.open(up).convert("RGB")
except Exception:
    st.error("This file could not be read as an image."); st.stop()
w, h = img.size
if max(w, h) > 1600:                                           # keep the demo responsive
    s = 1600 / max(w, h); img = img.resize((int(w * s), int(h * s))); w, h = img.size

bbox = None
if mode == "Detect people automatically":
    try:
        people = P.detect_people(img)
    except Exception as e:
        people = []; st.warning(f"Person detector unavailable ({e}). Using the whole image.")
    if people:
        k = st.sidebar.selectbox("Person", range(len(people)), format_func=lambda i: f"Person {i + 1} (score {people[i][4]:.2f})")
        bbox = people[k][:4]
    else:
        st.warning("No person detected - using the whole image (this differs from training; interpret with care).")
elif mode == "Enter box manually":
    c = st.sidebar.columns(2)
    x1 = c[0].number_input("x1", 0, w - 1, 0); y1 = c[1].number_input("y1", 0, h - 1, 0)
    x2 = c[0].number_input("x2", 1, w, w); y2 = c[1].number_input("y2", 1, h, h)
    if x2 > x1 and y2 > y1: bbox = [x1, y1, x2, y2]
    else: st.error("Box must satisfy x2 > x1 and y2 > y1."); st.stop()

with st.spinner("Predicting ..."):
    r = P.predict(img, bbox)

shown = img.copy()
ImageDraw.Draw(shown).rectangle(r["bbox"], outline="red", width=max(2, w // 200))
c1, c2, c3 = st.columns(3)
c1.image(shown, caption="Scene (red box = analysed person)", use_container_width=True)
c2.image(r["crop"], caption="Person crop given to the model", use_container_width=True)
if r["attention"] is not None:
    crop = np.asarray(r["crop"]).astype(float) / 255
    fig, ax = plt.subplots(); ax.imshow(crop); ax.imshow(r["attention"], cmap="jet", alpha=0.45); ax.axis("off")
    c3.pyplot(fig); c3.caption("Spatial attention (person branch)")
else:
    c3.info("This model variant has no attention module.")

if P.cfg["use_landmarks"]:
    if r["face_found"]: st.success("Face detected - landmark features were used.")
    else: st.warning("No face detected in the selected person - the missing-face fallback was used (landmarks = 0).")
    if r["landmark_note"]: st.warning(r["landmark_note"])

left, right = st.columns([3, 2])
with left:
    st.subheader("Emotion probabilities")
    ranked = r["ranked"]
    sel = [x for x in ranked if x[1] >= x[2]] if thr_mode.startswith("Above") else ranked[:5]
    if not sel:
        st.info("No emotion exceeded its tuned threshold; showing the top 5 instead."); sel = ranked[:5]
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(sel) + 1))
    ax.barh([s[0] for s in sel][::-1], [s[1] for s in sel][::-1], color="#3b6fb6"); ax.set_xlim(0, 1)
    ax.set_xlabel("probability (independent sigmoid per emotion)"); st.pyplot(fig)
    st.write("Predicted categories:", ", ".join(r["predicted"]) if r["predicted"] else "none above threshold")
with right:
    st.subheader("Valence / Arousal / Dominance")
    for k, v in r["vad"].items():
        st.metric(k.capitalize(), f"{v:.2f}"); st.progress(float(np.clip((v - 1) / 9, 0, 1)))
st.caption("Research prototype trained on EMOTIC; predictions are statistical estimates, not ground truth about a person's feelings.")

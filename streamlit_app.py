"""
EMOTIC emotion + VAD recognition — standalone Streamlit app (single file).

Needs ONLY the exported bundle from notebook Section 6:
    /kaggle/working/emotic_project/deploy/model_bundle.pth

Run:
    pip install -r requirements.txt
    streamlit run app.py -- --bundle model_bundle.pth
(or set the EMOTIC_BUNDLE environment variable, or type the path in the sidebar)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image, ImageDraw

st.set_page_config(page_title="EMOTIC Emotion Recognition", layout="wide")

# ----------------------------------------------------------------------------------
# Constants (must match training)
# ----------------------------------------------------------------------------------
LM_DIM = 136          # 68 landmarks x 2
NUM_EMOTIONS = 26
FIXED_SIDE = 512      # landmark-extraction letterbox size
MAX_UPSCALE = 3.0
CROP_PAD = 0.10       # +10 % padding around the person box


# ----------------------------------------------------------------------------------
# Model definition (identical to src/model.py so the saved state_dict loads)
# ----------------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels))

    def forward(self, x):
        avg = self.mlp(x.mean(dim=(2, 3)))
        mx = self.mlp(x.amax(dim=(2, 3)))
        return torch.sigmoid(avg + mx)[:, :, None, None]


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        desc = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(desc))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = x * self.channel(x)
        attn = self.spatial(x)
        return x * attn, attn


def make_backbone(name="resnet18", pretrained=False):
    if name == "resnet18":
        net = tvm.resnet18(weights=None)
    elif name == "resnet50":
        net = tvm.resnet50(weights=None)
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    dim = net.fc.in_features
    body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3, net.layer4)
    return body, dim


class Branch(nn.Module):
    def __init__(self, backbone, use_attention):
        super().__init__()
        self.body, self.dim = make_backbone(backbone)
        self.attn = CBAM(self.dim) if use_attention else None

    def forward(self, x):
        fmap = self.body(x)
        attn_map = None
        if self.attn is not None:
            fmap, attn_map = self.attn(fmap)
        return fmap.mean(dim=(2, 3)), attn_map


class EmoticNet(nn.Module):
    def __init__(self, use_context=True, use_landmarks=True, use_attention=True,
                 backbone="resnet18", hidden=512, dropout=0.3):
        super().__init__()
        self.use_context, self.use_landmarks, self.use_attention = use_context, use_landmarks, use_attention
        self.person = Branch(backbone, use_attention)
        fused = self.person.dim
        if use_context:
            self.context = Branch(backbone, use_attention)
            fused += self.context.dim
        if use_landmarks:
            self.landmark = nn.Sequential(
                nn.Linear(LM_DIM + 1, 256), nn.ReLU(inplace=True), nn.Dropout(0.1),
                nn.Linear(256, 128), nn.ReLU(inplace=True))
            fused += 128
        self.fusion = nn.Sequential(nn.Linear(fused, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.emotion_head = nn.Linear(hidden, NUM_EMOTIONS)
        self.vad_head = nn.Linear(hidden, 3)

    def forward(self, person, context=None, lm=None, face=None, return_attn=False):
        feats = []
        f, person_attn = self.person(person)
        feats.append(f)
        if self.use_context:
            f, _ = self.context(context)
            feats.append(f)
        if self.use_landmarks:
            feats.append(self.landmark(torch.cat([lm, face.view(-1, 1)], dim=1)))
        z = self.fusion(torch.cat(feats, dim=1))
        out = dict(emotion_logits=self.emotion_head(z), vad=torch.sigmoid(self.vad_head(z)))
        if return_attn:
            out["person_attention"] = person_attn
        return out


# ----------------------------------------------------------------------------------
# Landmarks (identical to src/landmarks.py)
# ----------------------------------------------------------------------------------
def create_landmark_detector(device="cpu"):
    import face_alignment
    try:
        return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                            device=device, flip_input=False, compile=False)
    except TypeError:
        return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                            device=device, flip_input=False)


def crop_person_np(image_rgb, bbox, pad=CROP_PAD):
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - pad * bw)); y1 = max(0, int(y1 - pad * bh))
    x2 = min(w, int(x2 + pad * bw)); y2 = min(h, int(y2 + pad * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, (0, 0)
    return np.ascontiguousarray(image_rgb[y1:y2, x1:x2]), (x1, y1)


def letterbox(img, side=FIXED_SIDE, max_upscale=MAX_UPSCALE):
    import cv2
    h, w = img.shape[:2]
    scale = min(side / max(h, w), max_upscale)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    left, top = (side - new_w) // 2, (side - new_h) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, scale, left, top


def detect_person_landmarks(detector, image_rgb, bbox):
    crop, (ox, oy) = crop_person_np(image_rgb, bbox)
    if crop is None:
        return None
    canvas, scale, left, top = letterbox(crop)
    try:
        landmarks, _scores, _ = detector.get_landmarks(canvas, return_landmark_score=True)
    except TypeError:
        landmarks = detector.get_landmarks(canvas)
    if landmarks is None or len(landmarks) == 0:
        return None
    areas = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in landmarks]
    pts = np.asarray(landmarks[int(np.argmax(areas))], dtype=np.float32)
    pts = (pts - np.array([left, top], np.float32)) / scale + np.array([ox, oy], np.float32)
    return pts.astype(np.float32)


def landmarks_to_feature(pts):
    if pts is None:
        return np.zeros(LM_DIM, dtype=np.float32)
    pts = np.asarray(pts, dtype=np.float32)
    centre = pts.mean(axis=0, keepdims=True)
    size = max(float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))), 1e-6)
    return ((pts - centre) / size).reshape(-1).astype(np.float32)


def crop_person_pil(image, bbox, pad=CROP_PAD):
    w, h = image.size
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
    x2, y2 = min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image
    return image.crop((x1, y1, x2, y2))


# ----------------------------------------------------------------------------------
# Predictor
# ----------------------------------------------------------------------------------
class EmoticPredictor:
    def __init__(self, bundle_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        b = torch.load(bundle_path, map_location=self.device, weights_only=False)
        self.cfg, self.classes = b["model_config"], list(b["classes"])
        self.thresholds = np.asarray(b["thresholds"], dtype=np.float32)
        self.vad_min, self.vad_max = b["vad_range"]
        allowed = ("use_context", "use_landmarks", "use_attention", "backbone", "hidden", "dropout")
        self.cfg = {k: v for k, v in self.cfg.items() if k in allowed}   # drop extra training-only keys
        self.model = EmoticNet(**self.cfg).to(self.device)
        self.model.load_state_dict(b["model"])
        self.model.eval()
        size = (b["image_size"], b["image_size"])
        self.tf = T.Compose([T.Resize(size), T.ToTensor(), T.Normalize(b["mean"], b["std"])])
        self._lm_detector, self._lm_error, self._person_detector = None, None, None

    def detect_people(self, image, score_thr=0.6, max_people=10):
        """COCO person boxes (Faster R-CNN MobileNetV3). Used only to choose WHO to analyse."""
        if self._person_detector is None:
            self._person_detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights="DEFAULT").to(self.device).eval()
        x = T.ToTensor()(image.convert("RGB")).to(self.device)
        with torch.no_grad():
            out = self._person_detector([x])[0]
        keep = [(*map(int, b.tolist()), float(s)) for b, l, s in
                zip(out["boxes"], out["labels"], out["scores"]) if int(l) == 1 and float(s) >= score_thr]
        return keep[:max_people]

    def _landmarks(self, image, bbox):
        if self._lm_detector is None and self._lm_error is None:
            try:
                self._lm_detector = create_landmark_detector(self.device.type)
            except Exception as e:
                self._lm_error = str(e)
        if self._lm_detector is None:
            return None
        try:
            return detect_person_landmarks(self._lm_detector, np.asarray(image.convert("RGB")), bbox)
        except Exception as e:
            self._lm_error = str(e)
            return None

    @torch.no_grad()
    def predict(self, image, bbox=None):
        image = image.convert("RGB")
        w, h = image.size
        bbox = [0, 0, w, h] if bbox is None else [int(v) for v in bbox]
        crop = crop_person_pil(image, bbox)
        person = self.tf(crop).unsqueeze(0).to(self.device)
        context = self.tf(image).unsqueeze(0).to(self.device) if self.cfg["use_context"] else None

        lm = face = None
        face_found, lm_note = False, None
        if self.cfg["use_landmarks"]:
            pts = self._landmarks(image, bbox)
            face_found = pts is not None
            if self._lm_error:
                lm_note = f"Landmark detector problem ({self._lm_error}); using the missing-face fallback."
            lm = torch.from_numpy(landmarks_to_feature(pts)).unsqueeze(0).to(self.device)
            face = torch.tensor([[1.0 if face_found else 0.0]], device=self.device)

        out = self.model(person, context, lm, face, return_attn=True)
        probs = torch.sigmoid(out["emotion_logits"])[0].cpu().numpy()
        vad = out["vad"][0].cpu().numpy() * (self.vad_max - self.vad_min) + self.vad_min

        attn_map = None
        attn = out.get("person_attention")
        if attn is not None:
            a = F.interpolate(attn, size=(crop.size[1], crop.size[0]), mode="bilinear", align_corners=False)[0, 0]
            a = a.cpu().numpy()
            attn_map = (a - a.min()) / (a.max() - a.min() + 1e-8)

        order = np.argsort(-probs)
        return dict(
            ranked=[(self.classes[i], float(probs[i]), float(self.thresholds[i])) for i in order],
            predicted=[self.classes[i] for i in range(len(probs)) if probs[i] >= self.thresholds[i]],
            vad=dict(valence=float(vad[0]), arousal=float(vad[1]), dominance=float(vad[2])),
            face_found=face_found, landmark_note=lm_note, crop=crop, attention=attn_map, bbox=bbox)


# ----------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model ...")
def load_predictor(path):
    return EmoticPredictor(path)


def draw_boxes(img, boxes, selected=None):
    out = img.copy()
    d = ImageDraw.Draw(out)
    width = max(2, img.size[0] // 200)
    for i, b in enumerate(boxes):
        color = "red" if (selected is None or i == selected) else "gray"
        d.rectangle(list(b[:4]), outline=color, width=width)
        d.text((b[0] + 4, b[1] + 4), str(i + 1), fill=color)
    return out


def render_result(P, img, bbox, thr_mode, all_boxes=None, selected=None):
    with st.spinner("Predicting ..."):
        r = P.predict(img, bbox)

    c1, c2, c3 = st.columns(3)
    c1.image(draw_boxes(img, all_boxes or [r["bbox"]], selected), caption="Scene (red = analysed person)")
    c2.image(r["crop"], caption="Person crop given to the model")
    if r["attention"] is not None:
        crop = np.asarray(r["crop"]).astype(float) / 255
        fig, ax = plt.subplots()
        ax.imshow(crop); ax.imshow(r["attention"], cmap="jet", alpha=0.45); ax.axis("off")
        c3.pyplot(fig); plt.close(fig)
        c3.caption("Spatial attention (person branch)")
    else:
        c3.info("This model variant has no attention module.")

    if P.cfg["use_landmarks"]:
        if r["face_found"]:
            st.success("Face detected - landmark features were used.")
        else:
            st.warning("No face detected for this person - missing-face fallback used (landmarks = 0).")
        if r["landmark_note"]:
            st.warning(r["landmark_note"])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Emotion probabilities")
        ranked = r["ranked"]
        if thr_mode.startswith("Above"):
            sel = [x for x in ranked if x[1] >= x[2]]
            if not sel:
                st.info("No emotion exceeded its tuned threshold; showing the top 5 instead.")
                sel = ranked[:5]
        else:
            sel = ranked[:5]
        fig, ax = plt.subplots(figsize=(6, 0.4 * len(sel) + 1))
        ax.barh([s[0] for s in sel][::-1], [s[1] for s in sel][::-1], color="#3b6fb6")
        ax.set_xlim(0, 1); ax.set_xlabel("probability (independent sigmoid per emotion)")
        st.pyplot(fig); plt.close(fig)
        st.write("**Predicted categories:**", ", ".join(r["predicted"]) if r["predicted"] else "none above threshold")
        with st.expander("All 26 emotions"):
            st.dataframe(pd.DataFrame(ranked, columns=["emotion", "probability", "threshold"]))
    with right:
        st.subheader("Valence / Arousal / Dominance")
        for k, v in r["vad"].items():
            st.metric(k.capitalize(), f"{v:.2f} / 10")
            st.progress(float(np.clip((v - 1) / 9, 0, 1)))


# ----------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=os.environ.get("EMOTIC_BUNDLE", "model_bundle.pth"))
ARGS, _ = ap.parse_known_args()

st.title("Facial emotion recognition with context, landmarks and attention")
st.caption("26 EMOTIC emotion categories (multi-label) + Valence / Arousal / Dominance (1-10).")

bundle = st.sidebar.text_input("Model bundle path", ARGS.bundle)
if not os.path.isfile(bundle):
    st.error(f"Model bundle not found: `{bundle}`\n\n"
             "Download `model_bundle.pth` from Kaggle "
             "(`/kaggle/working/emotic_project/deploy/model_bundle.pth`, created by notebook Section 6) "
             "and put it next to app.py, or enter its path in the sidebar.")
    st.stop()

P = load_predictor(bundle)
st.sidebar.write("Model:", {k: v for k, v in P.cfg.items() if k.startswith("use_")})
st.sidebar.write("Device:", str(P.device))
mode = st.sidebar.radio("Which person?", ["Detect people automatically", "Whole image", "Enter box manually"])
thr_mode = st.sidebar.radio("Show emotions", ["Above tuned thresholds", "Top 5 by probability"])

up = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Upload a photo to begin.")
    st.stop()

try:
    img = Image.open(up).convert("RGB")
except Exception:
    st.error("This file could not be read as an image.")
    st.stop()

w, h = img.size
if max(w, h) > 1600:                                   # keep the demo responsive
    s = 1600 / max(w, h)
    img = img.resize((int(w * s), int(h * s)))
    w, h = img.size

if mode == "Detect people automatically":
    try:
        people = P.detect_people(img)
    except Exception as e:
        people = []
        st.warning(f"Person detector unavailable ({e}). Using the whole image.")
    if not people:
        st.warning("No person detected - using the whole image (differs from training; interpret with care).")
        render_result(P, img, None, thr_mode)
    else:
        boxes = [p[:4] for p in people]
        analyse_all = st.sidebar.checkbox("Analyse all detected people", value=False)
        if analyse_all:
            tabs = st.tabs([f"Person {i + 1} ({people[i][4]:.2f})" for i in range(len(people))])
            for i, tab in enumerate(tabs):
                with tab:
                    render_result(P, img, boxes[i], thr_mode, boxes, i)
        else:
            k = st.sidebar.selectbox("Person", range(len(people)),
                                     format_func=lambda i: f"Person {i + 1} (score {people[i][4]:.2f})")
            render_result(P, img, boxes[k], thr_mode, boxes, k)
elif mode == "Enter box manually":
    c = st.sidebar.columns(2)
    x1 = c[0].number_input("x1", 0, w - 1, 0); y1 = c[1].number_input("y1", 0, h - 1, 0)
    x2 = c[0].number_input("x2", 1, w, w);     y2 = c[1].number_input("y2", 1, h, h)
    if x2 > x1 and y2 > y1:
        render_result(P, img, [x1, y1, x2, y2], thr_mode)
    else:
        st.error("Box must satisfy x2 > x1 and y2 > y1.")
else:
    render_result(P, img, None, thr_mode)

st.caption("Research prototype trained on EMOTIC. Predictions are statistical estimates, "
           "not ground truth about a person's feelings.")

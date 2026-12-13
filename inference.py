"""Inference pipeline used by the Streamlit app. Mirrors the training pipeline exactly:
  person crop (+10 % pad) -> 224 resize -> ImageNet norm; full scene -> 224 resize;
  landmarks -> face_alignment 68 pts -> centred/scaled 136-d vector (zeros + flag 0 when no face).
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import crop_person_pil
from landmarks import create_landmark_detector, detect_person_landmarks, landmarks_to_feature
from model import build_model


class EmoticPredictor:
    def __init__(self, bundle_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        b = torch.load(bundle_path, map_location=self.device, weights_only=False)
        self.cfg, self.classes = b["model_config"], b["classes"]
        self.thresholds = np.asarray(b["thresholds"], dtype=np.float32)
        self.vad_min, self.vad_max = b["vad_range"]
        self.model = build_model(**self.cfg, pretrained=False).to(self.device)
        self.model.load_state_dict(b["model"]); self.model.eval()
        size = (b["image_size"], b["image_size"])
        self.tf = T.Compose([T.Resize(size), T.ToTensor(), T.Normalize(b["mean"], b["std"])])
        self._lm_detector, self._lm_error, self._person_detector = None, None, None

    # ---------------- person detection (only for choosing WHO to analyse) ----------------
    def detect_people(self, image, score_thr=0.6, max_people=10):
        """COCO person boxes via torchvision Faster R-CNN (MobileNetV3). Returns [(x1,y1,x2,y2,score)]."""
        import torchvision
        if self._person_detector is None:
            self._person_detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights="DEFAULT").to(self.device).eval()
        x = T.ToTensor()(image.convert("RGB")).to(self.device)
        with torch.no_grad():
            out = self._person_detector([x])[0]
        keep = [(*map(int, b.tolist()), float(s)) for b, l, s in zip(out["boxes"], out["labels"], out["scores"])
                if int(l) == 1 and float(s) >= score_thr]
        return keep[:max_people]

    # ---------------- landmarks ----------------
    def _landmarks(self, image, bbox):
        if self._lm_detector is None and self._lm_error is None:
            try:
                self._lm_detector = create_landmark_detector(str(self.device.type))
            except Exception as e:                      # face_alignment not installed / weights unavailable
                self._lm_error = str(e)
        if self._lm_detector is None:
            return None, 0.0
        return detect_person_landmarks(self._lm_detector, np.asarray(image.convert("RGB")), bbox)

    # ---------------- main entry ----------------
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
            pts, quality = self._landmarks(image, bbox)
            face_found = pts is not None
            if self._lm_error:
                lm_note = f"landmark detector unavailable ({self._lm_error}); using the missing-face fallback"
            lm = torch.from_numpy(landmarks_to_feature(pts)).unsqueeze(0).to(self.device)
            face = torch.tensor([[1.0 if face_found else 0.0]], device=self.device)

        out = self.model(person, context, lm, face, return_attn=True)
        probs = torch.sigmoid(out["emotion_logits"])[0].cpu().numpy()
        vad = (out["vad"][0].cpu().numpy() * (self.vad_max - self.vad_min) + self.vad_min)
        attn = out.get("person_attention")
        attn_map = None
        if attn is not None:
            a = F.interpolate(attn, size=(crop.size[1], crop.size[0]), mode="bilinear", align_corners=False)[0, 0]
            a = a.cpu().numpy(); attn_map = (a - a.min()) / (a.max() - a.min() + 1e-8)
        order = np.argsort(-probs)
        return dict(probs=probs, predicted=[self.classes[i] for i in range(len(probs)) if probs[i] >= self.thresholds[i]],
                    ranked=[(self.classes[i], float(probs[i]), float(self.thresholds[i])) for i in order],
                    vad=dict(valence=float(vad[0]), arousal=float(vad[1]), dominance=float(vad[2])),
                    face_found=face_found, landmark_note=lm_note, crop=crop, attention=attn_map, bbox=bbox)

"""Landmark extraction + feature normalisation, identical to the notebook's pipeline
(face-alignment 68 points, 10 % padded person crop, 512 px letterbox, centre/size normalisation).

Only the Streamlit app / inference needs this: training uses the features you already saved.
"""
import numpy as np
import cv2

FIXED_SIDE = 512
MAX_UPSCALE = 3.0


def create_landmark_detector(device="cpu"):
    import face_alignment
    try:
        return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                            device=device, flip_input=False, compile=False)
    except TypeError:
        return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                            device=device, flip_input=False)


def crop_person(image_rgb, bbox, pad=0.10):
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - pad * bw)); y1 = max(0, int(y1 - pad * bh))
    x2 = min(w, int(x2 + pad * bw)); y2 = min(h, int(y2 + pad * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, (0, 0)
    return np.ascontiguousarray(image_rgb[y1:y2, x1:x2]), (x1, y1)


def letterbox(img, side=FIXED_SIDE, max_upscale=MAX_UPSCALE):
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
    """Returns (68x2 landmarks in full-image pixels, quality) or (None, 0.0)."""
    crop, (ox, oy) = crop_person(image_rgb, bbox)
    if crop is None:
        return None, 0.0
    canvas, scale, left, top = letterbox(crop)
    try:
        landmarks, scores, _ = detector.get_landmarks(canvas, return_landmark_score=True)
    except TypeError:
        landmarks, scores = detector.get_landmarks(canvas), None
    if landmarks is None or len(landmarks) == 0:
        return None, 0.0
    areas = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in landmarks]
    k = int(np.argmax(areas))
    pts = np.asarray(landmarks[k], dtype=np.float32)
    pts = (pts - np.array([left, top], np.float32)) / scale + np.array([ox, oy], np.float32)
    quality = float(np.mean(scores[k])) if scores is not None else 0.0
    return pts.astype(np.float32), quality


def landmarks_to_feature(pts):
    """68x2 pixel landmarks -> 136-d vector, centred on the face and divided by face size
    (exactly CELL 43 of the notebook). `None` -> zeros (missing-face representation)."""
    if pts is None:
        return np.zeros(136, dtype=np.float32)
    pts = np.asarray(pts, dtype=np.float32)
    centre = pts.mean(axis=0, keepdims=True)
    size = max(float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))), 1e-6)
    return ((pts - centre) / size).reshape(-1).astype(np.float32)

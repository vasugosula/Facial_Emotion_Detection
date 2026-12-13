"""PyTorch Dataset that reuses the notebook's cached annotations and saved landmark features.
Landmark extraction is NOT re-run: features come from landmark_features_<split>.npz."""
import os
import pickle
import warnings

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from common import (CACHE_NAME, CROP_PAD, DEFAULT_DATASET_PATH, FEATURE_SUBDIR, IMAGE_SIZE,
                    IMAGENET_MEAN, IMAGENET_STD, vad_to_unit)

ORIGINAL_ROOT = os.environ.get("EMOTIC_DATA", "/kaggle/input/emotic-dataset") # [KAGGLE CHANGE]


def crop_person_pil(image, bbox, pad=CROP_PAD):
    """Same crop rule as crop_person() used for landmark extraction (+10 % padding)."""
    w, h = image.size
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
    x2, y2 = min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image
    return image.crop((x1, y1, x2, y2))


def build_transforms(train):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    size = (IMAGE_SIZE, IMAGE_SIZE)
    if train:
        person = T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.85, 1.15)),
                            T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.ToTensor(), norm])
        context = T.Compose([T.Resize(size), T.RandomHorizontalFlip(),
                             T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.ToTensor(), norm])
    else:
        person = T.Compose([T.Resize(size), T.ToTensor(), norm])
        context = T.Compose([T.Resize(size), T.ToTensor(), norm])
    return person, context


class EmoticDataset(Dataset):
    def __init__(self, split, dataset_path=DEFAULT_DATASET_PATH, use_context=True, train=False,
                 limit=None, cache_name=CACHE_NAME, feature_subdir=FEATURE_SUBDIR, image_root=None):
        self.split, self.use_context, self.train = split, use_context, train
        self.dataset_path = dataset_path
        self.image_root = image_root or dataset_path        # e.g. a local-SSD copy of the images

        with open(os.path.join(os.environ.get("EMOTIC_CACHE_DIR", dataset_path), cache_name), "rb") as f:
            obj = pickle.load(f)
        d = obj["dataset"][split]
        self.classes = list(obj["emotion_encoder"].classes_)

        feat_path = os.path.join(os.environ.get("EMOTIC_CACHE_DIR", dataset_path), feature_subdir, f"landmark_features_{split}.npz")
        with np.load(feat_path, allow_pickle=False) as z:
            lm, det = z["features"].astype(np.float32), z["detected"].astype(np.float32)
            processed = z["processed"] if "processed" in z.files else None

        n = len(d["paths"])
        assert lm.shape == (n, 136), f"{split}: landmark features {lm.shape} != ({n}, 136)"
        assert det.shape == (n,) and d["emotions"].shape == (n, 26) and d["vad"].shape == (n, 3)
        if processed is not None and not bool(np.all(processed)):
            warnings.warn(f"{split}: {int((~processed.astype(bool)).sum())} people were not processed by "
                          f"landmark extraction (they are treated as 'no face').")
        if not np.isfinite(lm).all():
            warnings.warn(f"{split}: non-finite landmark values replaced by 0")
            lm = np.nan_to_num(lm)

        self.paths, self.bbox = list(d["paths"]), d["bbox"]
        self.emotions, self.vad = d["emotions"].astype(np.float32), d["vad"].astype(np.float32)
        self.vad_mask = d["vad_mask"].astype(np.float32)
        self.lm, self.face = lm, det

        self.indices = np.arange(n)
        if limit is not None and limit < n:                  # evenly spaced subset for smoke tests
            self.indices = np.linspace(0, n - 1, limit).astype(int)
        self.person_tf, self.context_tf = build_transforms(train)
        self.read_errors = 0

    def __len__(self):
        return len(self.indices)

    def _path(self, i):
        p = self.paths[i]
        if not os.path.isfile(p):
            p = p.replace(ORIGINAL_ROOT, self.image_root)
        return p

    def __getitem__(self, k):
        i = int(self.indices[k])
        try:
            with Image.open(self._path(i)) as im:
                im = im.convert("RGB")
            ok = True
        except Exception:
            im, ok = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)), False
            self.read_errors += 1
        person = self.person_tf(crop_person_pil(im, self.bbox[i]))
        context = self.context_tf(im) if self.use_context else torch.zeros(1)
        vad_mask = torch.from_numpy(self.vad_mask[i]) * (1.0 if ok else 0.0)
        return dict(person=person, context=context,
                    lm=torch.from_numpy(self.lm[i]),
                    face=torch.tensor([self.face[i]]),
                    emotion=torch.from_numpy(self.emotions[i]),
                    vad=torch.from_numpy(vad_to_unit(self.vad[i])).clamp(0, 1),
                    vad_mask=vad_mask, index=torch.tensor(i))

    def pos_weight(self, max_weight=10.0):
        """sqrt(neg/pos) per class, clipped -- softens EMOTIC's strong class imbalance."""
        e = self.emotions[self.indices]
        pos = e.sum(0).clip(min=1)
        neg = len(e) - pos
        return torch.tensor(np.sqrt(neg / pos).clip(1.0, max_weight), dtype=torch.float32)

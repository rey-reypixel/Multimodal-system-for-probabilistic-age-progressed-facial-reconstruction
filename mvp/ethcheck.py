"""Checking the ethnicity of GENERATED faces (bug R).

The demographic guard (faces.DemographicGuard) is a logistic regression on
ArcFace embeddings, trained on UTKFace's small real photos. On those it is
right 95% of the time when it is confident. On SDXL's 1024px studio
portraits it was confident on only 2-4 of 32 faces, and wrong on half of
them: a different kind of picture from what it learned.

The guard keeps its job on REAL photos (warnings, inferring ethnicity from
both parents). This module is only for scoring OUTPUTS. It compares three
checkers on two domains and keeps the one whose confident guesses stay
right on both:

  arcface_probe   the guard's recipe (LR on ArcFace), refit on the same split
  clip_zeroshot   CLIP ViT-L/14 against text like "a photo of an East Asian person"
  clip_probe      LR on CLIP ViT-L/14 image embeddings, trained on UTKFace

Real domain: held-out UTKFace adults. Generated domain: SDXL portraits whose
ethnicity is known (text-only prompts per ethnicity, plus our own
age-progressed outputs, all East Asian by eye).

A checker only speaks when it is confident; below its threshold it says
"unknown" and the face is judged by eye. Same rule as the guard: a flag
must rarely be wrong when it fires.

Everything heavy (torch, transformers) is imported lazily, so the pure
parts are tested without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

import faces

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"     # MIT licence
CLASSES = ("black", "east asian", "south asian", "white")   # what UTKFace can teach
CLASS_TEXT = {"black": "a Black", "east asian": "an East Asian",
              "south asian": "a South Asian", "white": "a white"}
ZS_TEMPLATES = ("a photo of {} person", "a portrait photo of {} person",
                "a close-up photo of the face of {} person")
ZS_LOGIT_SCALE = 100.0           # CLIP's own temperature
MAX_ERROR = faces.MAX_WARNING_ERROR      # 5%, as for the guard
MIN_N_REAL = faces.MIN_CONFIDENT_N       # 20 confident guesses to trust a threshold on UTKFace
MIN_N_GEN = 10                           # the generated set is small (~80 faces)
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.3, 0.96, 0.05))
CHECKERS = ("arcface_probe", "clip_zeroshot", "clip_probe")


def l2n(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def class_prompts(classes: Sequence[str] = CLASSES) -> dict:
    return {c: [t.format(CLASS_TEXT[c]) for t in ZS_TEMPLATES] for c in classes}


def zeroshot_probs(img_emb: np.ndarray, text_emb: dict, classes: Sequence[str] = CLASSES,
                   scale: float = ZS_LOGIT_SCALE) -> np.ndarray:
    """(n, k) probabilities. text_emb: {class: (m, d) embeddings of its
    templates}; each class is the mean of its templates, renormalised."""
    T = l2n(np.stack([l2n(text_emb[c]).mean(axis=0) for c in classes]))
    return softmax(scale * l2n(img_emb) @ T.T)


def fit_probe(X: np.ndarray, y: Sequence[str], seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    clf.fit(l2n(X), np.asarray(y))
    return clf


def probe_probs(clf, X: np.ndarray, classes: Sequence[str] = CLASSES) -> np.ndarray:
    """Probabilities in CLASSES order (columns the probe never saw stay 0)."""
    p = clf.predict_proba(l2n(X))
    out = np.zeros((len(p), len(classes)))
    for j, c in enumerate(clf.classes_):
        if c in classes:
            out[:, list(classes).index(c)] = p[:, j]
    return out


def evaluate(probs: np.ndarray, y_true: Sequence[str], classes: Sequence[str] = CLASSES) -> dict:
    """Accuracy, the coverage/error table, and how often each class was
    predicted for each true class (to see e.g. East Asian read as Black)."""
    y = np.asarray(y_true)
    pred = np.asarray(classes)[probs.argmax(axis=1)] if len(probs) else np.array([])
    confusion = {t: {p: int(((y == t) & (pred == p)).sum()) for p in classes}
                 for t in sorted(set(y.tolist()))}
    return {"n": int(len(y)),
            "accuracy": float((pred == y).mean()) if len(y) else None,
            "table": faces.confidence_table(probs, classes, y, list(THRESHOLDS)),
            "confusion": confusion}


def _row(table: list, t: float) -> dict:
    return next(r for r in table if abs(r["threshold"] - t) < 1e-9)


def choose_threshold(real_table: list, gen_table: list, max_error: float = MAX_ERROR,
                     min_n_real: int = MIN_N_REAL, min_n_gen: int = MIN_N_GEN) -> Optional[float]:
    """Lowest cut-off whose confident guesses meet the error bar on BOTH
    domains, with enough of them on each. None = not trustworthy -> by eye."""
    ok = []
    for r in real_table:
        t = r["threshold"]
        g = _row(gen_table, t)
        if all(x["n"] >= n and x["error"] is not None and x["error"] <= max_error
               for x, n in ((r, min_n_real), (g, min_n_gen))):
            ok.append(t)
    return min(ok) if ok else None


def pick_checker(results: dict) -> Optional[str]:
    """results: {name: {"threshold": float|None, "gen_coverage": float}}.
    Among checkers with a trustworthy threshold, the one that speaks on the
    most generated faces. None = no automatic check (judge by eye)."""
    ok = {k: v for k, v in results.items() if v.get("threshold") is not None}
    return max(ok, key=lambda k: (ok[k]["gen_coverage"], k)) if ok else None


@dataclass
class OutputEthnicityChecker:
    """The chosen checker, ready to score outputs. kind: "clip_zeroshot" or
    "clip_probe" (CLIP image embeddings) or "arcface_probe" (ArcFace)."""
    kind: str
    threshold: float
    classes: tuple = CLASSES
    clf: object = None                 # probes
    text_emb: Optional[dict] = None    # zero-shot
    report: dict = field(default_factory=dict)

    @property
    def needs_clip(self) -> bool:
        return self.kind.startswith("clip")

    def probs(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        if self.kind == "clip_zeroshot":
            return zeroshot_probs(X, self.text_emb, self.classes)
        return probe_probs(self.clf, X, self.classes)

    def judge(self, emb: Optional[np.ndarray], asked: str) -> dict:
        """{"est_ethnicity", "ethnicity_kept"}: "unknown"/None unless confident.
        Asked ethnicities the checker can't tell apart (e.g. "latino/hispanic")
        are never judged."""
        out = {"est_ethnicity": "unknown", "ethnicity_kept": None}
        if emb is None:
            return out
        p = self.probs(emb)[0]
        i = int(np.argmax(p))
        if p[i] >= self.threshold:
            out["est_ethnicity"] = self.classes[i]
            if asked in self.classes:
                out["ethnicity_kept"] = bool(self.classes[i] == asked)
        return out


class ClipEmbedder:
    """CLIP ViT-L/14 image and text embeddings (unit length), fp16 on GPU."""

    def __init__(self, model_id: str = CLIP_MODEL_ID, device: Optional[str] = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.dtype = dtype

    def images(self, images, batch: int = 64) -> np.ndarray:
        from PIL import Image
        out = []
        for i in range(0, len(images), batch):
            chunk = [im if isinstance(im, Image.Image) else Image.open(im) for im in images[i:i + batch]]
            chunk = [im.convert("RGB") for im in chunk]
            x = self.proc(images=chunk, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            with self.torch.no_grad():
                out.append(self._image_features(x).float().cpu().numpy())
        return l2n(np.concatenate(out)) if out else np.zeros((0, 768), np.float32)

    # Spelled out instead of get_image_features / get_text_features: newer
    # transformers return an output object from those, older ones a tensor.
    # Tower -> pooled output -> projection is what both compute.
    def _image_features(self, pixel_values):
        m = self.model
        return m.visual_projection(m.vision_model(pixel_values=pixel_values).pooler_output)

    def _text_features(self, input_ids, attention_mask=None):
        m = self.model
        return m.text_projection(m.text_model(input_ids=input_ids,
                                              attention_mask=attention_mask).pooler_output)

    def texts(self, texts: Sequence[str]) -> np.ndarray:
        x = self.proc(text=list(texts), return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            return l2n(self._text_features(x["input_ids"], x.get("attention_mask")).float().cpu().numpy())

    def text_embeddings(self, classes: Sequence[str] = CLASSES) -> dict:
        return {c: self.texts(t) for c, t in class_prompts(classes).items()}

    def close(self):
        import gc
        self.model = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
